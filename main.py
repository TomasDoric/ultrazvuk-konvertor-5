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


def make_lowpass_kernel(cutoff_hz, fs, num_taps=63):
    """Vytvorí FIR low-pass filter pomocou čistého NumPy (sinc + Hamming okno)."""
    if num_taps % 2 == 0:
        num_taps += 1
    fc = min(float(cutoff_hz) / float(fs), 0.49)
    n = np.arange(num_taps, dtype=np.float32)
    mid = (num_taps - 1) / 2.0
    # Bezpečný výpočet sinc(2 * fc * (n - mid))
    h = 2.0 * fc * np.sinc(2.0 * fc * (n - mid))
    window = np.hamming(num_taps).astype(np.float32)
    kernel = h * window
    kernel_sum = np.sum(kernel)
    if kernel_sum != 0:
        kernel /= kernel_sum
    return kernel.astype(np.float32)


class RealtimeHeterodyneProcessor:
    """
    Priebežne prevádza bloky ultrazvuku do počuteľného pásma
    pomocou čistého NumPy (bez scipy). Udržuje fázu aj pamäť filtra.
    """
    def __init__(self, input_sr, output_sr=48000, carrier_hz=40000.0, cutoff_hz=10000.0):
        self.input_sr = int(input_sr)
        self.output_sr = int(output_sr)
        self.carrier_hz = float(carrier_hz)
        self.phase = 0.0

        self.kernel = make_lowpass_kernel(cutoff_hz, self.input_sr, num_taps=63)
        self.filter_state = np.zeros(len(self.kernel) - 1, dtype=np.float32)

    def set_carrier(self, carrier_hz):
        self.carrier_hz = float(carrier_hz)

    def process_block(self, block_float32):
        n = len(block_float32)
        if n == 0:
            return np.zeros(0, dtype=np.int16)

        # 1. Kontinuálna fáza nosnej sínusoidy (bez praskania medzi blokmi)
        phase_inc = 2.0 * np.pi * self.carrier_hz / self.input_sr
        phases = self.phase + np.arange(n, dtype=np.float64) * phase_inc
        self.phase = float((phases[-1] + phase_inc) % (2.0 * np.pi))

        carrier = np.cos(phases).astype(np.float32)
        mixed = block_float32 * carrier

        # 2. Stavový low-pass filter (nadväzuje na predchádzajúci blok)
        extended = np.concatenate((self.filter_state, mixed))
        filtered = np.convolve(extended, self.kernel, mode="valid")
        self.filter_state = mixed[-(len(self.kernel) - 1):].copy()

        # 3. Prevzorkovanie na 48 kHz pre spoľahlivý výstup do Bluetooth slúchadiel
        if self.input_sr != self.output_sr:
            out_len = max(1, int(round(len(filtered) * self.output_sr / self.input_sr)))
            x_old = np.linspace(0.0, 1.0, len(filtered), endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
            out = np.interp(x_new, x_old, filtered).astype(np.float32)
        else:
            out = filtered

        # 4. Jemné zosilnenie a ochrana proti orezaniu (clipping)
        out = np.clip(out * 3.0, -0.95, 0.95)
        return (out * 32767.0).astype(np.int16)


class UltrasoundRealtimeApp(App):
    def build(self):
        self.title = "Ultrazvukovy Konvertor"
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

        recorder = AudioRecord(
            MediaRecorderAudioSource.UNPROCESSED,
            self.input_sr, in_channel, encoding, in_min_buf * 2
        )
        if recorder.getState() != AudioRecord.STATE_INITIALIZED:
            recorder = AudioRecord(
                MediaRecorderAudioSource.MIC,
                self.input_sr, in_channel, encoding, in_min_buf * 2
            )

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
2. Uprav buildozer.spec (odstránenie scipy)
Klikni na + Code, vlož tento skript a spusti ho:

Python
import re

with open("/content/buildozer.spec", "r", encoding="utf-8") as f:
    text = f.read()

updates = {
    "title": "Ultrazvukovy Konvertor",
    "package.name": "ultrazvuk",
    "package.domain": "org.tvojejmeno",
    "source.include_exts": "py,png,jpg,kv,atlas",
    "requirements": "python3,kivy,numpy,pyjnius",
    "android.permissions": "RECORD_AUDIO,MODIFY_AUDIO_SETTINGS",
    "android.api": "33",
    "android.minapi": "24",
    "android.archs": "arm64-v8a",
}

for key, val in updates.items():
    pattern = rf"^#?\s*{re.escape(key)}\s*=.*$"
    replacement = f"{key} = {val}"
    if re.search(pattern, text, flags=re.MULTILINE):
        text = re.sub(pattern, replacement, text, count=1, flags=re.MULTILINE)
    else:
        text += f"\n{replacement}\n"

with open("/content/buildozer.spec", "w", encoding="utf-8") as f:
    f.write(text)

print("Hotovo! buildozer.spec je aktualizovaný (bez scipy).")
