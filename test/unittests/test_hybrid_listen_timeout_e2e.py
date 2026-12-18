"""End-to-end tests for the hybrid listening window timeout.

In HYBRID listen mode the voice loop stays in WAITING_CMD after an
interaction, so follow-up utterances need no wake word. ``listen_timeout``
(``listener.listen_timeout``, default 45 s, documented in the README) bounds
that window: once this many seconds have passed since the last wake word
detection (tracked in ``last_ww``, refreshed by the converse hook
``_handle_extend_listening``), the loop must return to DETECT_WAKEWORD and a
wake word is required again.

Restores the semantics of the classic ovos-listener
(``ovos_listener/mic.py``: ``time.time() - self._listen_ts > self.listen_timeout
-> back to WAKEWORD``), which the dinkum rewrite dropped even though the
config key stayed in the documentation.

The window ends after ``listen_timeout`` seconds of *silence*: every
transcribed follow-up utterance refreshes the interaction timestamp.
"""

import time
import unittest

from ovos_plugin_manager.templates.hotwords import HotWordEngine
from ovoscope.voice_loop import MiniVoiceLoop, MockStreamingSTT
from ovoscope.voice_loop import MiniVoiceLoop, MockFileMicrophone, MockHotWordEngine

from ovos_dinkum_listener.voice_loop.hotwords import HotwordContainer
from ovos_dinkum_listener.voice_loop.voice_loop import (
    ListeningMode,
    ListeningState,
)

CHUNK_SIZE = 2048
SILENCE = bytes(CHUNK_SIZE)
NEVER = 10**9


class EngineAdapter(HotWordEngine):
    """The container only feeds ``HotWordEngine`` instances."""

    def __init__(self, mock: MockHotWordEngine):
        super().__init__(mock.key_phrase, {"module": "mock"})
        self.mock = mock

    def update(self, chunk: bytes):
        self.mock.update(chunk)

    def found_wake_word(self) -> bool:
        return self.mock.found_wake_word()

    def reset(self):
        self.mock.reset()


class SilentMic(MockFileMicrophone):
    """Feeds silent chunks. Arms HYBRID/WAITING_CMD on the first read, because
    ``run()`` resets the loop state when it starts, and logs the state before
    each read."""

    def __init__(self, loop, chunk_count=25):
        super().__init__(b"", chunk_size=CHUNK_SIZE, silence_chunks=0)
        self._chunks = [SILENCE] * chunk_count
        self.loop = loop
        self.observed = []

    def read_chunk(self):
        if self._idx == 0:
            self.loop.state = ListeningState.WAITING_CMD
        self.observed.append(self.loop.state)
        return super().read_chunk()


class TestHybridListenTimeoutE2E(unittest.TestCase):
    def setUp(self):
        self._loaded_before = HotwordContainer._loaded.is_set()
        HotwordContainer._loaded.set()
        self.addCleanup(self._restore_loaded)

    def _restore_loaded(self):
        if not self._loaded_before:
            HotwordContainer._loaded.clear()

    @staticmethod
    def _entry():
        """A never-firing listen wake word, so the DETECT_WAKEWORD state has
        a LISTEN engine to feed."""
        return {
            "engine": EngineAdapter(MockHotWordEngine("hey_mycroft", trigger_after=NEVER)),
            "sound": None,
            "bus_event": None,
            "utterance": None,
            "stt_lang": "en-us",
            "listen": True,
            "wakeup": False,
            "stopword": False,
        }

    def _run(self, listen_timeout=45.0, seconds_since_last_ww=0.0):
        """Drive the loop in HYBRID mode with the given timeout and an
        artificial wake-word timestamp."""
        harness = MiniVoiceLoop(ww_instances={})
        loop = harness.voice_loop
        loop.hotwords = HotwordContainer(bus=harness.bus)
        loop.hotwords._plugins = {"hey_mycroft": self._entry()}

        mic = SilentMic(loop)
        loop.mic = mic
        mic.on_exhausted = loop.stop

        # start() reads Configuration() for the listen mode and resets
        # last_ww — override everything afterwards, on purpose.
        loop.start()
        loop.listen_mode = ListeningMode.HYBRID
        loop.listen_timeout = listen_timeout
        loop.last_ww = time.time() - seconds_since_last_ww

        loop.run()
        return loop, mic

    def test_expired_window_requires_wake_word_again(self):
        """last_ww older than listen_timeout => back to DETECT_WAKEWORD."""
        loop, mic = self._run(listen_timeout=45.0, seconds_since_last_ww=100.0)

        self.assertEqual(mic.observed[0], ListeningState.WAITING_CMD)
        # first chunk in the window-expired branch: state resets immediately
        self.assertTrue(
            all(state == ListeningState.DETECT_WAKEWORD
                for state in mic.observed[1:]),
            f"loop did not return to wake word mode: {set(mic.observed)}",
        )
        self.assertEqual(loop.state, ListeningState.DETECT_WAKEWORD)

    def test_active_window_keeps_listening(self):
        """last_ww inside listen_timeout => stays in WAITING_CMD."""
        loop, mic = self._run(listen_timeout=45.0, seconds_since_last_ww=3.0)

        self.assertTrue(
            all(state == ListeningState.WAITING_CMD
                for state in mic.observed),
            f"loop left the hybrid window although it should be active: "
            f"{set(mic.observed)}",
        )
        self.assertEqual(loop.state, ListeningState.WAITING_CMD)

    def test_never_woken_is_noop(self):
        """last_ww unset (-1) means no interaction happened yet: the guard
        must not fire (the loop is in WAITING_CMD here for test purposes
        only) and the branch must stay silent."""
        loop, mic = self._run(listen_timeout=45.0, seconds_since_last_ww=-100.0)

        self.assertTrue(
            all(state == ListeningState.WAITING_CMD
                for state in mic.observed),
            f"timeout fired although no wake word was ever detected: "
            f"{set(mic.observed)}",
        )


class _MarkingMic(MockFileMicrophone):
    """Feeds scripted chunks. When it observes BEFORE_COMMAND (the wake word
    has just been detected), it rewinds ``last_ww`` to 46 s ago — so the
    45 s hybrid window counts as *already expired* for the rest of the run —
    and disarms the mock wake-word engine so it cannot fire a second time
    while the loop walks the trailing silence."""

    def __init__(self, loop, chunks, ww_engine):
        super().__init__(b"", chunk_size=CHUNK_SIZE, silence_chunks=0)
        self._chunks = list(chunks)
        self.loop = loop
        self.ww_engine = ww_engine
        self.marked_at = None

    def read_chunk(self):
        if (
            self.marked_at is None
            and self.loop.state == ListeningState.BEFORE_COMMAND
        ):
            self.loop.last_ww = time.time() - 46.0
            self.marked_at = self.loop.last_ww
            self.ww_engine.trigger_after = NEVER
        return super().read_chunk()


class TestHybridWindowRefreshE2E(unittest.TestCase):
    """Full wake/word/command cycle through the real state machine:
    a transcribed follow-up utterance inside the hybrid window must refresh
    the interaction timestamp — the window ends after listen_timeout seconds
    of *silence*, not after a fixed period since the wake word."""

    def _run_cycle(self, transcript):
        """WW -> spoken command -> trailing silence, whole machine."""
        ww = MockHotWordEngine("hey_mycroft", trigger_after=3)
        stt = MockStreamingSTT(transcript=transcript)
        harness = MiniVoiceLoop(ww_instances={"hey_mycroft": ww},
                                stt_instance=stt)
        loop = harness.voice_loop
        chunks = (
            [SILENCE] * 6                            # wake word fires
            + [self._speech(i) for i in range(12)]   # command spoken
            + [SILENCE] * 15                         # end of utterance
            + [SILENCE] * 25                         # extra hybrid silence
        )
        mic = _MarkingMic(loop, chunks, ww)
        loop.mic = mic
        mic.on_exhausted = loop.stop

        loop.start()  # reads real Configuration(), overridden right after
        loop.listen_mode = ListeningMode.HYBRID
        loop.listen_timeout = 45.0
        loop.run()
        return loop, mic

    @staticmethod
    def _speech(marker: int) -> bytes:
        # non-silent chunk as far as the harness VAD is concerned
        return bytes([marker % 255 + 1]) * CHUNK_SIZE

    def test_transcribed_followup_refreshes_window(self):
        loop, mic = self._run_cycle(transcript="wie spät ist es")
        self.assertIsNotNone(mic.marked_at, "wake word never fired")
        self.assertGreater(
            loop.last_ww, mic.marked_at,
            "a transcribed follow-up must refresh the hybrid window",
        )
        self.assertEqual(loop.state, ListeningState.WAITING_CMD)

    def test_empty_transcription_keeps_window_aging_and_expires(self):
        loop, mic = self._run_cycle(transcript="")
        self.assertIsNotNone(mic.marked_at, "wake word never fired")
        # nothing was said -> no refresh; the trailing silence then ages the
        # 40 s mark past the 45 s window and the loop requires the wake word
        self.assertEqual(loop.last_ww, mic.marked_at)
        self.assertEqual(loop.state, ListeningState.DETECT_WAKEWORD)


if __name__ == "__main__":
    unittest.main()
