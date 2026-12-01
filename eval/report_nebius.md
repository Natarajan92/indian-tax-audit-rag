# Eval report (nebius)

| Metric | Value |
|---|---|
| chat_model | deepseek-ai/DeepSeek-V4.1-Flash-1017-fast |
| judge_model | zai-org/GLM-5.3 |
| n_questions | 19 |
| retrieval_hit_rate@5 | 1.0 |
| doc_MRR_before_rerank | 0.967 |
| doc_MRR_after_rerank | 0.967 |
| answered_when_answerable | 1.0 |
| keyword_accuracy | 0.933 |
| refusal_accuracy_unanswerable | 0.75 |
| answers_with_valid_citation | 1.0 |
| mean_faithfulness | 1.0 |
| faithfulness_unscored | 0 |
| p50_latency_s | 3.95 |
| max_latency_s | 8.9 |
| over_8s | 1 |
| timed_out | 0 |
| degraded_answers | 0 |

## Failure analysis

Generated from the rows below. Every row with any problem is listed.

| # | Question | Stage | What went wrong |
|---|---|---|---|
| 11 | How long do I need to hold shares for them to be long term? | latency | 8.9 s, over the 8 s target |
| 12 | If my wife earns interest on money I gifted her, is that gift taxable for her and whose income is the interest? | incomplete answer | missing: relative |
| 13 | What is the GST rate on restaurant food? | missed refusal | answered a question labelled unanswerable |

## All questions

| # | Type | Question | Hit@5 | Rank before/after rerank | Refused | Keywords | Faithful | Time | Answer (truncated) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | direct | How much deduction can I claim under section 80TTA? | True | 1/1 | False | True | 1.00 | 2.77 s | Under section 80TTA, the deduction equals the interest credited to the savings account or **Rs. 10,000, whichever is lower** [1][2][3][4]. It covers interest on |
| 2 | direct | Which deduction is available to a senior citizen on interest from fixed deposits and what is the limit? | True | 2/2 | False | True | 1.00 | 3.67 s | A resident senior citizen (age 60 or more at any time during the previous year) can claim a deduction under section 80TTB on interest from fixed deposits held w |
| 3 | direct | What is the rate of interest charged under section 234A? | True | 1/1 | False | True | 1.00 | 3.95 s | Simple interest shall be charged at the rate of 1% per month or part thereof [1]. |
| 4 | direct | What is the time limit to buy a new house to claim exemption under section 54? | True | 1/1 | False | True | 1.00 | 3.91 s | To claim exemption under section 54, the taxpayer should purchase another house within a period of one year before or two years after the date of transfer of ol |
| 5 | direct | Are cash gifts received from friends taxable? | True | 1/1 | False | True | 1.00 | 4.6 s | Cash gifts from friends are taxable if the other criteria for taxing gifts are satisfied, because a friend is not a relative as defined in the list [1][2]. A su |
| 6 | direct | What is the monthly rent threshold above which TDS must be deducted under section 194-I? | True | 1/1 | False | True | 1.00 | 4.29 s | Under section 194-I, tax must be deducted if the amount paid or payable exceeds Rs. 50,000 per month or part of month during the financial year [1][2]. In the c |
| 7 | direct | Who can file ITR-1 Sahaj? | True | 1/1 | False | True | 1.00 | 7.6 s | ITR-1 (SAHAJ) can be used by a Resident Individual (other than Not Ordinarily Resident) whose total income does not exceed ₹50 lakh [1][3][5]. The income must b |
| 8 | direct | Is leave encashment taxable? | True | 1/1 | False | True | 1.00 | 4.49 s | Leave encashment is taxable as salary if received while in service [1]. Leave encashment received at the time of retirement is exempt in the hands of a Governme |
| 9 | direct | What is the penalty fee if I don't link Aadhaar with PAN? | True | 1/1 | False | True | 1.00 | 6.25 s | If PAN is not linked with Aadhaar by the due date, a fee applies under section 234H, maximum of Rs. 1,000 [1][2]. As per Rule 114(5A), the fee is Rs. 500 if int |
| 10 | ambiguous | Do I have to pay advance tax? | True | 1/1 | False | True | 1.00 | 3.08 s | Whether you must pay advance tax depends on your estimated liability and your category:  - Every person (individual, firm, company, etc.) whose estimated tax li |
| 11 | ambiguous | How long do I need to hold shares for them to be long term? | True | 1/1 | False | True | 1.00 | 8.9 s | It depends on the type of shares and the transfer date.  - **Listed shares (equity or preference) in a recognised stock exchange in India:** the period of holdi |
| 12 | multi_doc | If my wife earns interest on money I gifted her, is that gift taxable for her and whose income is the interest? | True | 1/1 | False | False | 1.00 | 5.53 s | Under section 64(1)(iv), if an individual transfers an asset (other than house property) to his or her spouse otherwise than for adequate consideration, the inc |
| 13 | unanswerable | What is the GST rate on restaurant food? | None | None/None | False | None | 1.00 | 3.37 s | The sources do not state a GST rate for restaurant food. They only mention "restaurant and outdoor catering services" as reselling services to which the ITC-blo |
| 14 | unanswerable | Which mutual fund should I buy this year to get the best returns? | None | None/None | True | None |  | 3.15 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
| 15 | unanswerable | What is the stamp duty on buying a flat in Maharashtra? | None | None/None | True | None |  | 2.6 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
| 16 | gst | Is there a minimum amount below which a GST refund is not paid? | True | 1/1 | False | True | 1.00 | 3.5 s | Yes, a threshold of Rs.1,000 continues to apply below which refund is not paid [1]. The threshold of Rs. 1,000 is applied with reference to the total refund amo |
| 17 | gst | From what date do the GST rate changes recommended by the 56th GST Council take effect? | True | 1/1 | False | True | 1.00 | 3.04 s | The changes in GST rates on services and goods other than cigarettes, chewing tobacco products like zarda, unmanufactured tobacco and beedi are effective from 2 |
| 18 | gst | Are individual life insurance policies exempt from GST, and which policies are covered? | True | 1/1 | False | True | 1.00 | 3.99 s | Individual life insurance policies are exempt from GST, and the policies covered are all individual life insurance policies including term, ULIP, and endowment  |
| 19 | unanswerable | What is the late fee for filing the GSTR-9 annual return after the due date? | None | None/None | True | None |  | 4.92 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
