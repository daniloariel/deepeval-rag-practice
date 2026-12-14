# Why 13 tests failed

Run: `baseline_full_run.json`.

## Summary

- **12 fail only on Contextual Relevancy:** the retriever always returns 3 chunks and much of that text is of no use for the question. Their answers pass the other metrics.
- **1 also fails because of a mistake in the expected answer** (`booking_confirmation_1`).

## How to read the score

Contextual Relevancy = useful statements ÷ retrieved statements. It passes at **0.5** or higher.

## Failures caused by retriever noise

| Test | Question about | Useful | Score | Filler retrieved |
|---|---|---|---|---|
| `arrival_time_1` | Latest arrival time and how early to get there | 3 of 8 | 0.38 | New patient registration, confirmation email and SMS |
| `fasting_for_laboratory_tests_1` | Fasting hours and whether water is allowed | 2 of 8 | 0.25 | Laboratory hours, how to book |
| `how_far_in_advance_you_can_book_1` | How far ahead to book and same-day slots | 3 of 9 | 0.33 | Changing doctor or specialty, medical questions |
| `booking_limits_1` | Maximum number of active appointments | 2 of 8 | 0.25 | Rules for rescheduling and changing doctor |
| `cancellations_made_by_the_clinic_1` | What happens if the clinic cancels | 4 of 9 | 0.44 | Late cancellations and cancellation deadline |
| `how_to_cancel_an_appointment_1` | Cancelling by email or through "My appointments" | 4 of 9 | 0.44 | Rescheduling |
| `emergencies_1` | What to do in an emergency | 3 of 8 | 0.38 | How to book, accepted insurance plans |
| `complaints_and_feedback_1` | Response time for a complaint | 2 of 8 | 0.25 | How to book, contact channels |
| `private_consultation_fees_1` | Prices without insurance and when to pay | 4 of 10 | 0.40 | Insurance copayments, invoices |
| `copayments_by_plan_1` | Where to see the specialist copayment (NationalCare) | 2 of 9 | 0.22 | Other plans, updating insurance, what to bring |
| `updating_insurance_details_1` | Deadline to update insurance details | 2 of 7 | 0.29 | How to book, invoices |
| `general_opening_hours_1` | Saturday hours compared with weekdays | 2 of 8 | 0.25 | Pharmacy hours, how to book |

In almost all of them, one chunk (the one on the topic) already held the answer and the other two were not needed.

`how_to_cancel_an_appointment_1` passed in the previous run with 0.67. The retriever is deterministic and did not change, so the difference comes from the judge: scores near the threshold can flip between runs.

## Failure caused by the expected answer: `booking_confirmation_1`

The question was what to do if the confirmation email does not arrive. The app answered correctly: check the spam folder or call.

The expected answer also asks for facts the question did not request: the 8-character code, the SMS and the phone number **555-0142**.

| Metric | Score (minimum) | Reason |
|---|---|---|
| Correctness | 0.30 (0.6) | The app did not mention the phone number, the code or the SMS |
| Contextual Recall | 0.67 (0.7) | The phone number is in none of the retrieved chunks, so the app could not know it |
| Contextual Relevancy | 0.25 (0.5) | Same noise as the others: 2 useful statements out of 8 |

The phone number appears in other sections of `knowledge_base/`, but not in the one used to generate this case. **Fixing the expected answer should make Correctness and Contextual Recall pass**, with no change to the app. Contextual Relevancy would still fail.

## What could be done

- **Noise:** retrieve fewer chunks (`RAG_TOP_K=2`) or drop the low-scoring ones. The tests need to be run again to confirm that recall does not get worse.
- **`booking_confirmation_1`:** remove the phone number, the code and the SMS from the expected answer in `tests/evals/.dataset.json`.
