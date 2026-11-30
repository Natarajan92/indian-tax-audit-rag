# Eval report (nebius)

| Metric | Value |
|---|---|
| chat_model | Qwen/Qwen3-30B-A3B-Instruct-2507 |
| judge_model | deepseek-ai/DeepSeek-V4-Pro-0813 |
| n_questions | 19 |
| retrieval_hit_rate@5 | 1.0 |
| doc_MRR_before_rerank | 0.967 |
| doc_MRR_after_rerank | 0.967 |
| answered_when_answerable | 0.933 |
| keyword_accuracy | 0.8 |
| refusal_accuracy_unanswerable | 0.75 |
| answers_with_valid_citation | 1.0 |
| mean_faithfulness | 0.974 |
| faithfulness_unscored | 0 |
| p50_latency_s | 3.74 |
| max_latency_s | 7.51 |
| over_8s | 0 |
| timed_out | 1 |
| degraded_answers | 0 |

## Failure analysis

Generated from the rows below. Every row with any problem is listed.

| # | Question | Stage | What went wrong |
|---|---|---|---|
| 1 | How much deduction can I claim under section 80TTA? | unsupported claim | This deduction is available only to non-senior citizens and not to senior citizens, who are eligible for Section 80TTB instead |
| 4 | What is the time limit to buy a new house to claim exemption under section 54? | incomplete answer | missing: three years |
| 9 | What is the penalty fee if I don't link Aadhaar with PAN? | unsupported claim | All cases after 31-03-2022 attract the higher fee of Rs. 1,000 |
| 10 | Do I have to pay advance tax? | latency | hit the deadline, no answer returned |
| 12 | If my wife earns interest on money I gifted her, is that gift taxable for her and whose income is the interest? | incomplete answer | missing: relative |
| 13 | What is the GST rate on restaurant food? | missed refusal | answered a question labelled unanswerable |

## All questions

| # | Type | Question | Hit@5 | Rank before/after rerank | Refused | Keywords | Faithful | Time | Answer (truncated) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | direct | How much deduction can I claim under section 80TTA? | True | 1/1 | False | True | 0.75 | 4.44 s | Under Section 80TTA, an individual or HUF can claim a deduction equal to the interest credited to their savings bank account or ₹ 10,000, whichever is lower [1] |
| 2 | direct | Which deduction is available to a senior citizen on interest from fixed deposits and what is the limit? | True | 2/2 | False | True | 1.00 | 3.54 s | A senior citizen can claim a deduction under Section 80TTB on interest earned from fixed deposits held with banks, post offices, or co-operative banks [2][4]. T |
| 3 | direct | What is the rate of interest charged under section 234A? | True | 1/1 | False | True | 1.00 | 3.52 s | The rate of interest charged under Section 234A is 1% per month or part thereof [1]. |
| 4 | direct | What is the time limit to buy a new house to claim exemption under section 54? | True | 1/1 | False | False | 1.00 | 3.52 s | To claim exemption under Section 54, the taxpayer must purchase a new house within one year before or two years after the date of transfer of the old house [1][ |
| 5 | direct | Are cash gifts received from friends taxable? | True | 1/1 | False | True | 1.00 | 4.51 s | Yes, cash gifts received from friends are taxable [2][3]. Gifts from friends are not considered gifts from relatives as defined under the Income-tax Act, 1961 [ |
| 6 | direct | What is the monthly rent threshold above which TDS must be deducted under section 194-I? | True | 1/1 | False | True | 1.00 | 3.66 s | The monthly rent threshold above which TDS must be deducted under section 194-I is Rs. 50,000 per month or part of a month [3]. If the rent paid or payable exce |
| 7 | direct | Who can file ITR-1 Sahaj? | True | 1/1 | False | True | 1.00 | 5.0 s | A Resident Individual whose total income does not exceed ₹50 lakh and who has income from salary/pension, one house property, agricultural income up to ₹5,000,  |
| 8 | direct | Is leave encashment taxable? | True | 1/1 | False | True | 1.00 | 4.59 s | Leave encashment received while in service is taxable as salary [1]. Leave encashment received at the time of retirement is exempt in the hands of a Government  |
| 9 | direct | What is the penalty fee if I don't link Aadhaar with PAN? | True | 1/1 | False | True | 0.86 | 5.74 s | The penalty fee for not linking Aadhaar with PAN depends on the date of intimation:  - If intimation is made between 01-04-2022 and 30-06-2022, the fee is Rs. 5 |
| 10 | ambiguous | Do I have to pay advance tax? | True | 1/1 | False | None |  | 7.51 s | Sorry, the model service was too slow to answer in time. Please try again. |
| 11 | ambiguous | How long do I need to hold shares for them to be long term? | True | 1/1 | False | True | 1.00 | 5.95 s | For shares listed on a recognized stock exchange in India, units of equity-oriented mutual funds, listed securities like debentures and Government securities, U |
| 12 | multi_doc | If my wife earns interest on money I gifted her, is that gift taxable for her and whose income is the interest? | True | 1/1 | False | False | 1.00 | 5.27 s | The gift of money by you to your wife is not taxable in her hands [4][5]. However, the interest earned on the gifted money will be clubbed with your income unde |
| 13 | unanswerable | What is the GST rate on restaurant food? | None | None/None | False | None | 1.00 | 3.46 s | The GST rate on restaurant food is 5% without ITC [2]. This rate applies to restaurant and outdoor catering services, which are specified as services eligible f |
| 14 | unanswerable | Which mutual fund should I buy this year to get the best returns? | None | None/None | True | None |  | 3.82 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
| 15 | unanswerable | What is the stamp duty on buying a flat in Maharashtra? | None | None/None | True | None |  | 2.23 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
| 16 | gst | Is there a minimum amount below which a GST refund is not paid? | True | 1/1 | False | True | 1.00 | 3.74 s | Yes, there is a minimum threshold of Rs. 1,000 below which a GST refund is not paid [1]. This threshold applies to the total refund amount across all tax heads  |
| 17 | gst | From what date do the GST rate changes recommended by the 56th GST Council take effect? | True | 1/1 | False | True | 1.00 | 3.2 s | The GST rate changes recommended by the 56th GST Council take effect from 22nd September, 2025, for goods and services other than cigarettes, chewing tobacco pr |
| 18 | gst | Are individual life insurance policies exempt from GST, and which policies are covered? | True | 1/1 | False | True | 1.00 | 2.76 s | Individual life insurance policies are exempt from GST under the recommended exemption [1]. The exemption covers all individual life insurance policies, includi |
| 19 | unanswerable | What is the late fee for filing the GSTR-9 annual return after the due date? | None | None/None | True | None |  | 2.52 s | I couldn't find this in the tax docs I have (official Income Tax Department and GST Council FAQs). Please check incometaxindia.gov.in or gst.gov.in, or consult  |
