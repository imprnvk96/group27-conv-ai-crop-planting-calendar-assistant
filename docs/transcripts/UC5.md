# UC5 – Contextual follow-ups (harvest, why) without repeating crop/region

- Type: use_case
- Fixed today: 2026-12-06
- Result: **PASS**

## Turn 1

**User:** soybean in Maharashtra from 15 June to 15 July

**Intent:** `provide_info` · **Action:** `SUGGEST`

**Bot:**

Here are the best planting windows for **soybean** in **Maharashtra**:

**1. Kharif season**
- Best (optimal): 20 Jun 2027 – 5 Jul 2027 (16 days)
- Also acceptable: 6 Jul 2027 – 15 Jul 2027 (10 days)
- Estimated harvest: 28 Sep 2027 – 23 Oct 2027
- Note: Sow only after 100 mm of rainfall.

Ask 'why?' or 'when will I harvest?', or change any detail.

_Based on a sample calendar – please verify with your local agriculture office._

## Turn 2

**User:** when will I harvest?

**Intent:** `ask_harvest` · **Action:** `ANSWER_FOLLOWUP`

**Bot:**

If you plant soybean in Maharashtra between 20 Jun 2027 and 5 Jul 2027, expect to harvest around 28 Sep 2027 to 13 Oct 2027.

## Turn 3

**User:** why?

**Intent:** `ask_explain` · **Action:** `ANSWER_FOLLOWUP`

**Bot:**

I picked **20 Jun 2027 to 5 Jul 2027** because that is where your available dates overlap the **optimal** Kharif window for soybean in Maharashtra in the sample calendar (16 days). Optimal windows are ranked first, then longer overlaps. Note: Sow only after 100 mm of rainfall.
