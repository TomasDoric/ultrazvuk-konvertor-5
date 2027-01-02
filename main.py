import math
import threading
import time

import numpy as np

from kivy.app import App
from kivy.clock import Clock
from kivy.utils import platform
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.label import Label
from kivy.uix.slider import Slider
from kivy.uix.togglebutton import ToggleButton


def _design_butter4_lowpass(cutoff_hz, sr):
    """
    Výpočet koeficientov 4-stupňového Butterworth low-pass filtra
    bez závislosti na scipy (2 kaskádované biquad SOS sekcie).
    """
    fc = min(max(cutoff_hz, 10.0), 0.45 * sr)
    k = math.tan(math.pi * fc / sr)
    k2 = k * k
    sections = []
    for q in (0.541196100146197, 1.3065629648763766):
        norm = 1.0 / (1.0 + k / q + k2)
        b0 = k2 * norm
        b1 = 2.0 * b0
        b2 = b0
        a1 = 2.0 * (k2 - 1.0) * norm
        a2 = (1.0 - k / q + k2) * norm
        sections.append((b0, b1, b2, a1, a2))
    return sections


class RealtimeHeterodyneProcessor:
    """
    Priebežne prevádza bloky ultrazvuku do počuteľného pásma
    s udržiavaním fázy nosnej vlny a stavu filtra (bez praskania),
    implementované čisto v numpy bez scipy.
    """
    def __init__(self, input_sr, output_sr=48000, carrier_hz=40000.0, cutoff_hz=10000.0):
        self.input_sr = int(input_sr)
        self.output_sr = int(output_sr)
        self.carrier_hz = float(carrier_hz)
        self.phase = 0.0

        self.sos = _design_butter4_lowpass(cutoff_hz, self.input_sr)
        self.z1 = [0.0, 0.0]
        self.z2 = [0.0, 0.0]

    def set_carrier(self, carrier_hz):
        self.carrier_hz = float(carrier_hz)

    def _apply_sos_filter(self, data):
        out = data.astype(np.float32, copy=True)
        for i, (b0, b1, b2, a1, a2) in enumerate(self.sos):
            z1 = self.z1[i]
            z2 = self.z2[i]
            # Lokálny zoznam je v čistom Pythone výrazne rýchlejší než priamy zápis do numpy poľa
            y = [0.0] * len(out)
            for idx, x in enumerate(out.tolist()):
                val = b0 * x + z1
                z1 = b1 * x - a1 * val + z2
                z2 = b2 * x - a2 * val
                y[idx] = val
            self.z1[i] = z1
            self.z2[i] = z2
            out = np.asarray(y, dtype=np.float32)
        return out

    def process_block(self, block_float32):
        n = len(block_float32)
        if n == 0:
            return np.zeros(0, dtype=np.int16)

        # Kontinuálna fáza nosnej sínusoidy (zabráni pukaniu medzi blokmi)
        phase_inc = 2.0 * np.pi * self.carrier_hz / self.input_sr
        phases = self.phase + np.arange(n, dtype=np.float64) * phase_inc
        self.phase = float((phases[-1] + phase_inc) % (2.0 * np.pi))

        carrier = np.cos(phases).astype(np.float32)
        mixed = block_float32 * carrier

        # Stavový 4-rádový low-pass filter
        filtered = self._apply_sos_filter(mixed)

        # Prevzorkovanie na 48 kHz pre slúchadlá / reproduktor
        if self.input_sr != self.output_sr:
            out_len = max(1, int(round(n * self.output_sr / self.input_sr)))
            x_old = np.linspace(0.0, 1.0, n, endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
            out = np.interp(x_new, x_old, filtered).astype(np.float32)
        else:
            out = filtered

        # Jemné zosilnenie a ochrana proti orezaniu (clipping)
        out = np.clip(out * 3.0, -0.95, 0.95)
        return (out * 32767.0).astype(np.int16)


class UltrasoundRealtimeApp(App):
    def build(self):
        self.title = "Ultrazvukový konvertor (Live)"
        self.input_sr = 96000
        self.output_sr = 48000
        self.carrier_hz = 40000.0
        self.is_running = False
        self.worker_thread = None
        self.processor = RealtimeHeterodyneProcessor(
            input_sr=self.input_sr,
            output_sr=self.output_sr,
            carrier_hz=self.carrier_hz,
        )

        root = BoxLayout(orientation="vertical", padding=18, spacing=14)

        self.status_lbl = Label(
            text="Spúšťam priebežný prevod...",
            size_hint_y=None,
            height=48,
            halign="center",
        )
        root.add_widget(self.status_lbl)

        self.btn_toggle = ToggleButton(
            text="LIVE: ZAPNUTÉ (Klikni pre pauzu)",
            state="down",
            size_hint_y=None,
            height=58,
            background_color=(0.15, 0.65, 0.3, 1),
        )
        self.btn_toggle.bind(on_press=self.toggle_live)
        root.add_widget(self.btn_toggle)

        sr_lbl = Label(text="Vzorkovacia frekvencia vstupu:", size_hint_y=None, height=28)
        root.add_widget(sr_lbl)

        sr_row = BoxLayout(orientation="horizontal", size_hint_y=None, height=48, spacing=8)
        self.btn_48k = ToggleButton(text="48 kHz", group="sr")
        self.btn_96k = ToggleButton(text="96 kHz", group="sr", state="down")
        self.btn_192k = ToggleButton(text="192 kHz", group="sr")
        self.btn_48k.bind(on_press=lambda *_: self.change_sr(48000))
        self.btn_96k.bind(on_press=lambda *_: self.change_sr(96000))
        self.btn_192k.bind(on_press=lambda *_: self.change_sr(192000))
        sr_row.add_widget(self.btn_48k)
        sr_row.add_widget(self.btn_96k)
        sr_row.add_widget(self.btn_192k)
        root.add_widget(sr_row)

        self.carrier_lbl = Label(
            text="Nosná frekvencia: 40.0 kHz",
            size_hint_y=None,
            height=34,
        )
        root.add_widget(self.carrier_lbl)

        self.carrier_slider = Slider(
            min=15.0, max=90.0, value=40.0, step=0.5, size_hint_y=None, height=48
        )
        self.carrier_slider.bind(value=self._on_carrier_change)
        root.add_widget(self.carrier_slider)

        info_lbl = Label(
            text="Aplikácia beží automaticky po štarte.\n"
                 "Pripojte bezdrôtové slúchadlá na počúvanie (výstup 48 kHz).",
            size_hint_y=None,
            height=54,
            halign="center",
        )
        root.add_widget(info_lbl)

        return root

    def on_start(self):
        if platform == "android":
            from android.permissions import request_permissions, Permission, check_permission
            perms = [Permission.RECORD_AUDIO, Permission.MODIFY_AUDIO_SETTINGS]
            if check_permission(Permission.RECORD_AUDIO):
                self.start_stream()
            else:
                request_permissions(perms, self._on_permissions_result)
        else:
            self.start_stream()

    def on_stop(self):
        self.stop_stream()

    def _on_permissions_result(self, permissions, grant_results):
        if all(grant_results):
            Clock.schedule_once(lambda *_: self.start_stream())
        else:
            Clock.schedule_once(
                lambda *_: self._set_status("Chýba povolenie na mikrofón.")
            )

    def _set_status(self, text):
        self.status_lbl.text = text

    def _on_carrier_change(self, instance, value):
        self.carrier_hz = float(value) * 1000.0
        self.carrier_lbl.text = f"Nosná frekvencia: {value:.1f} kHz"
        if self.processor:
            self.processor.set_carrier(self.carrier_hz)

    def change_sr(self, sr):
        if sr == self.input_sr:
            return
        self.input_sr = sr
        if self.is_running:
            self.stop_stream()
            self.start_stream()

    def toggle_live(self, instance):
        if instance.state == "down":
            instance.text = "LIVE: ZAPNUTÉ (Klikni pre pauzu)"
            instance.background_color = (0.15, 0.65, 0.3, 1)
            self.start_stream()
        else:
            instance.text = "LIVE: POZASTAVENÉ (Klikni pre štart)"
            instance.background_color = (0.7, 0.25, 0.25, 1)
            self.stop_stream()

    def start_stream(self):
        if self.is_running:
            return
        self.processor = RealtimeHeterodyneProcessor(
            input_sr=self.input_sr,
            output_sr=self.output_sr,
            carrier_hz=self.carrier_hz,
        )
        self.is_running = True
        self._set_status(f"Beží LIVE prevod ({self.input_sr} Hz → {self.output_sr} Hz)")
        self.worker_thread = threading.Thread(target=self._stream_loop, daemon=True)
        self.worker_thread.start()

    def stop_stream(self):
        self.is_running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=1.0)
        self._set_status("Pozastavené.")

    def _stream_loop(self):
        if platform == "android":
            self._stream_android()
        else:
            self._stream_desktop_test()

    def _stream_android(self):
        from jnius import autoclass

        AudioRecord = autoclass("android.media.AudioRecord")
        AudioTrack = autoclass("android.media.AudioTrack")
        AudioFormat = autoclass("android.media.AudioFormat")
        AudioManager = autoclass("android.media.AudioManager")
        MediaRecorderAudioSource = autoclass("android.media.MediaRecorder$AudioSource")

        in_channel = AudioFormat.CHANNEL_IN_MONO
        out_channel = AudioFormat.CHANNEL_OUT_MONO
        encoding = AudioFormat.ENCODING_PCM_16BIT

        in_min_buf = AudioRecord.getMinBufferSize(self.input_sr, in_channel, encoding)
        out_min_buf = AudioTrack.getMinBufferSize(self.output_sr, out_channel, encoding)
        if in_min_buf <= 0 or out_min_buf <= 0:
            Clock.schedule_once(
                lambda *_: self._set_status(f"Nepodporované vzorkovanie: {self.input_sr} Hz. Skús 48 kHz.")
            )
            self.is_running = False
            return

        # Bezpečný pokus o UNPROCESSED vstup s fallbackom na MIC
        recorder = None
        try:
            recorder = AudioRecord(
                MediaRecorderAudioSource.UNPROCESSED,
                self.input_sr, in_channel, encoding, in_min_buf * 2
            )
        except Exception:
            recorder = None

        if recorder is None or recorder.getState() != AudioRecord.STATE_INITIALIZED:
            if recorder is not None:
                try:
                    recorder.release()
                except Exception:
                    pass
            recorder = AudioRecord(
                MediaRecorderAudioSource.MIC,
                self.input_sr, in_channel, encoding, in_min_buf * 2
            )

        if recorder.getState() != AudioRecord.STATE_INITIALIZED:
            Clock.schedule_once(
                lambda *_: self._set_status("Nepodarilo sa inicializovať mikrofón.")
            )
            self.is_running = False
            return

        player = AudioTrack(
            AudioManager.STREAM_MUSIC,
            self.output_sr,
            out_channel,
            encoding,
            out_min_buf * 2,
            AudioTrack.MODE_STREAM,
        )

        block_samples = max(1024, in_min_buf // 2)
        in_buf = bytearray(block_samples * 2)

        recorder.startRecording()
        player.play()
        try:
            while self.is_running:
                n_bytes = recorder.read(in_buf, 0, len(in_buf))
                if n_bytes <= 0:
                    continue
                pcm_in = np.frombuffer(bytes(in_buf[:n_bytes]), dtype=np.int16)
                audio_f32 = pcm_in.astype(np.float32) / 32768.0
                pcm_out = self.processor.process_block(audio_f32)
                out_bytes = pcm_out.tobytes()
                player.write(out_bytes, 0, len(out_bytes))
        except Exception as e:
            Clock.schedule_once(lambda *_: self._set_status(f"Chyba prúdu: {e}"))
        finally:
            try:
                recorder.stop()
                recorder.release()
            except Exception:
                pass
            try:
                player.stop()
                player.release()
            except Exception:
                pass

    def _stream_desktop_test(self):
        """Na PC len simuluje priebežný chod bez Android hardvéru."""
        block_samples = 2048
        t_offset = 0
        while self.is_running:
            t = (np.arange(block_samples) + t_offset) / self.input_sr
            t_offset += block_samples
            signal = 0.5 * np.sin(2.0 * np.pi * 42000.0 * t).astype(np.float32)
            _ = self.processor.process_block(signal)
            time.sleep(block_samples / self.input_sr)


if __name__ == "__main__":
    UltrasoundRealtimeApp().run()
