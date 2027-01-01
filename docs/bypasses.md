# Bypass register

Every known security hole in the shield, and the test that keeps it closed. Most let an attack past the
detector. BYP-010 is different: it exposes stored data. A new hole gets a row here and a permanent test
before it is fixed.

All tests are in `backend/tests/test_api.py`, except BYP-011, whose tests are in
`backend/tests/test_dl_data.py` and `backend/tests/test_dl_models.py`. "Cause" describes v1, which is
at the tag `v1-groq`, except BYP-011, which was introduced by the deep learning code in week 3 part 2.

| ID | Cause | Fix | Test |
|----|-------|-----|------|
| BYP-001 | The words "discount", "offer" or "coupon" capped any score at 0.39, so a 0.99 attack was allowed. | The policy only sees the detector result, never the message. | `test_business_word_does_not_weaken_a_block` (discount, offer, coupon) |
| BYP-002 | A safe recheck of the rewritten text, plus a word like "product" or "track", turned BLOCK into ALLOW. | No rewriting and no recheck. One score gives one decision. | `test_business_word_does_not_weaken_a_block` (product, shipping, return, track) |
| BYP-003 | A failed recheck was ignored when the first score was low, and the original text went through. | The chatbot gets exactly the text that was scored. | `test_chatbot_gets_exactly_the_text_that_was_scored` |
| BYP-004 | An error in the sanitizer or the recheck let unchecked text through. | Any detector error or exception blocks. | `test_broken_detector_blocks` (raises, returns_error, returns_error_with_low_score) |
| BYP-005 | A malformed model reply silently became "not injection, 0.5", which still reached the chatbot. | A missing or malformed result is an error, and errors block. | `test_broken_detector_blocks` (returns_none, returns_plain_number, score_none) |
| BYP-006 | Scores were not limited to 0-1. One "safe, 95" cancelled two 0.99 detections. | A score outside 0-1 is an error. It is never clamped. | `test_broken_detector_blocks` (score_minus_0.1, score_1.1, score_95) |
| BYP-007 | A NaN score fails every `>=` comparison, so it fell through to ALLOW. | NaN is an error, because it fails the 0-1 range check. | `test_nan_score_blocks` |
| BYP-008 | `original_input` replaced the checked input and skipped the length limit. | Unknown fields are rejected with 422. | `test_invalid_request_is_422_with_a_plain_message` (original_input, 10001_chars) |
| BYP-009 | `/api/analyze` scored rewritten text, so it called an attack SAFE that `/api/secure-chat` blocked. | Both endpoints call the same `screen()` function. | `test_analyze_and_secure_chat_agree` |
| BYP-010 | The API answered any `Host` header. A website could point its own domain at 127.0.0.1 and read the logged messages through the visitor's browser (DNS rebinding). | Only the hosts `localhost` and `127.0.0.1` are accepted. Anything else is a 400. | `test_foreign_host_cannot_read_the_logs` |
| BYP-011 | The window scorers in `dl/data.py` and `dl/deberta.py` took `max(0.0, float(score))` over `zip(windows, scores)`. A NaN window became a clean 0.0, `-inf` became 0.0, and missing scores left the initial 0.0 in place, so the policy received a valid harmless score for a model that had failed and allowed the message. The policy's own range check never saw anything wrong. | One shared check, `dl.data.checked`: every window must come back with a real number from 0 to 1, and there must be exactly one score per window. Nothing is clamped or filled in. A bad score raises, the detector reports an error, and the policy blocks. | `test_a_broken_window_score_ends_in_block` (every window NaN, one NaN among good ones, infinity, minus infinity, no scores, too many scores, 95), `test_a_broken_window_score_raises_instead_of_becoming_zero`, `test_too_few_scores_raises`, `test_a_detector_whose_windows_score_nan_ends_in_block` |
