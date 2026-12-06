import unittest

from plugins.showrunner.kaggle import KaggleError, kaggle_render_dispatch


class KaggleRenderRoutingTests(unittest.TestCase):
    def test_local_is_default_and_does_not_evaluate_remote_callbacks(self):
        def unexpected():
            self.fail("local rendering must not inspect or submit Kaggle jobs")

        self.assertIsNone(kaggle_render_dispatch("local", ["s1"], unexpected, unexpected))

    def test_kaggle_dispatches_one_supported_batch(self):
        submitted = []
        result = kaggle_render_dispatch(
            "kaggle", ["s1"], lambda: None,
            lambda: submitted.append("request") or {"request_id": "request-123456", "status": "submitted"},
        )
        self.assertEqual(result["job"]["request_id"], "request-123456")
        self.assertFalse(result["resumed"])
        self.assertEqual(submitted, ["request"])

    def test_kaggle_resumes_an_existing_job_without_duplicate_submission(self):
        existing = {"request_id": "request-123456", "status": "running"}
        result = kaggle_render_dispatch(
            "kaggle", ["s1"], lambda: existing,
            lambda: self.fail("must resume the existing request"),
        )
        self.assertIs(result["job"], existing)
        self.assertTrue(result["resumed"])

    def test_kaggle_rejects_oversized_batch_before_remote_callbacks(self):
        def unexpected():
            self.fail("invalid batches must be rejected before remote work")

        with self.assertRaisesRegex(KaggleError, "1-8 shots"):
            kaggle_render_dispatch("kaggle", [f"s{i}" for i in range(9)], unexpected, unexpected)

    def test_unknown_backend_is_an_explicit_error(self):
        with self.assertRaisesRegex(KaggleError, "Unknown Showrunner render backend"):
            kaggle_render_dispatch("typo", ["s1"], lambda: None, lambda: {})


if __name__ == "__main__":
    unittest.main()
