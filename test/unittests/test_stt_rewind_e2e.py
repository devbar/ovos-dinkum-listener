"""End-to-end regression test: the STT rewind buffer must survive wake.

``listener.utterance_chunks_to_rewind`` (-> ``num_stt_rewind_chunks``) keeps
the last N chunks *before* the wake word in `stt_chunks`, so a command
merged into the wake word isn't cropped. Those chunks were streamed into
the STT engine at wake, but `stt_audio_bytes` — the buffer used for
`save_utterances`, `stt_audio_callback` and, critically, as the source of
`_vad_remove_silence` (active by default: remove_silence=true in the
shipped ovos-config) — was reset to empty, dropping the rewind out of the
trimmed/recorded audio. The loop then silently cropped the first word(s).

This test drives the real DinkumVoiceLoop: speech chunks are fed *before*
and while the mock wake word fires, and the audio captured at
`stt_audio_callback` must begin with the rewound chunks.
"""

import unittest

from ovoscope.voice_loop import MiniVoiceLoop, MockFileMicrophone, MockHotWordEngine, MockStreamingSTT

from ovos_dinkum_listener.voice_loop.hotwords import HotwordContainer
from ovos_dinkum_listener.voice_loop.voice_loop import ListeningState

CHUNK_SIZE = 2048
CHUNK_SECONDS = CHUNK_SIZE / 2 / 16000
SILENCE = bytes(CHUNK_SIZE)
NEVER = 10**9


def speech_chunk(index: int) -> bytes:
    """Distinct non-silent chunk per index."""
    return bytes([index % 255 + 1]) * CHUNK_SIZE


class ScriptedMic(MockFileMicrophone):
    """Feeds scripted chunks and, once the wake word has fired (loop enters
    BEFORE_COMMAND), disarms the mock wake-word engine so the trailing
    silence cannot fire it a second time."""

    def __init__(self, loop, chunks, ww_engine):
        super().__init__(b"", chunk_size=CHUNK_SIZE, silence_chunks=0)
        self.loop = loop
        self._chunks = list(chunks)
        self.ww_engine = ww_engine

    def read_chunk(self):
        if self.loop.state == ListeningState.BEFORE_COMMAND:
            self.ww_engine.trigger_after = NEVER
        return super().read_chunk()


class TestSttRewindE2E(unittest.TestCase):
    def setUp(self):
        self._loaded_before = HotwordContainer._loaded.is_set()
        HotwordContainer._loaded.set()
        self.addCleanup(self._restore_loaded)

    def _restore_loaded(self):
        if not self._loaded_before:
            HotwordContainer._loaded.clear()

    def test_rewind_chunks_are_part_of_the_utterance_audio(self):
        ww = MockHotWordEngine("hey_mycroft", trigger_after=4)
        stt = MockStreamingSTT(transcript="wie spät ist es")
        harness = MiniVoiceLoop(ww_instances={"hey_mycroft": ww},
                                stt_instance=stt)
        loop = harness.voice_loop

        captured = []
        loop.stt_audio_callback = lambda audio, ctx: captured.append(audio)

        pre_ww = [speech_chunk(i) for i in range(4)]        # cmd starts DURING wake word
        command = [speech_chunk(i) for i in range(10, 22)]  # the actual command
        chunks = pre_ww + command + [SILENCE] * 15 + [SILENCE] * 10

        mic = ScriptedMic(loop, chunks, ww)
        loop.mic = mic
        mic.on_exhausted = loop.stop

        loop.start()
        loop.vad_pre_wake_enabled = False  # keep the state machine literal
        loop.run()

        self.assertTrue(captured, "no utterance audio was captured at all")

        rewind = b"".join(pre_ww[-(loop.num_stt_rewind_chunks + 1):])
        self.assertEqual(
            loop.state, ListeningState.DETECT_WAKEWORD,
            f"loop ended in {loop.state}",
        )
        self.assertTrue(
            captured[0].startswith(rewind),
            "stt_audio_bytes does not start with the rewind chunks — "
            "the pre-wake-word audio was dropped from the utterance buffer "
            "(and with remove_silence=true it would be trimmed out of the "
            "transcription audio as well)",
        )
        # and the command audio itself is present after the rewind
        self.assertIn(b"".join(command[:2]), captured[0])


if __name__ == "__main__":
    unittest.main()
