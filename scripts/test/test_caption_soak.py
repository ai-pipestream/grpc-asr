"""Run with the same bindings and PYTHONPATH as caption-soak.py."""
import runpy
import unittest
from pathlib import Path

from ai.pipestream.asr.v1 import asr_service_pb2 as pb


validate = runpy.run_path(str(Path(__file__).with_name("caption-soak.py")))["validate"]


def final(text, suppressed=False):
    return pb.TranscribeResponse(final_segment=pb.Segment(text=text, suppressed=suppressed))


def trailer(count=1, duration=2000):
    return pb.TranscribeResponse(complete=pb.TranscriptComplete(
        segment_count=count, duration_ms=duration))


class CaptionSoakTest(unittest.TestCase):
    def test_counts_all_finals_but_only_unsuppressed_speech(self):
        stream = [final("noise", True), final("  "), final("hello"), trailer(3)]
        self.assertEqual(validate(stream, 0, 2000), (3, 1, 0, 0, 2000))

    def test_caption_and_rounding(self):
        end = trailer(duration=1999)
        end.complete.audio_caption_summary.window_count = 1
        end.complete.audio_caption_summary.generated_tokens = 7
        event = pb.TranscribeResponse(audio_caption=pb.AudioCaptionWindow(generated_tokens=7))
        stream = [final("hello"), event, end]
        self.assertEqual(validate(stream, 1, 2000), (1, 1, 1, 7, 1999))
        end.complete.audio_caption_summary.generated_tokens = 8
        with self.assertRaisesRegex(RuntimeError, "unexpected captions"):
            validate(stream, 1, 2000)

    def test_no_speech(self):
        for segment in [final("noise", True), final("  ")]:
            with self.subTest(segment=segment), self.assertRaisesRegex(RuntimeError, "speech"):
                validate([segment, trailer()], 0, 2000)

    def test_bad_trailers(self):
        warning = trailer()
        warning.complete.decode_warnings.add()
        for suffix, reason in [
            ([], "missing trailer"),
            ([warning], "incomplete decode"),
            ([trailer(), trailer()], "event after trailer"),
            ([trailer(count=2)], "segments"),
            ([trailer(duration=1998)], "duration"),
            ([trailer(duration=2002)], "duration"),
        ]:
            with self.subTest(suffix=suffix), self.assertRaisesRegex(RuntimeError, reason):
                validate([final("hello"), *suffix], 0, 2000)


if __name__ == "__main__":
    unittest.main()
