# UC2 – Slot filling across turns (crop -> region -> dates)

- Type: use_case
- Fixed today: 2026-12-06
- Result: **PASS**

## Turn 1

**User:** I want to plant maize

**Intent:** `provide_info` · **Action:** `ASK_SLOT`

**Bot:**

In which region are you planting maize? Options: Karnataka, Maharashtra, Punjab, Uttar Pradesh, West Bengal.

## Turn 2

**User:** Karnataka

**Intent:** `provide_info` · **Action:** `ASK_SLOT`

**Bot:**

When are you available to plant maize in Karnataka? (e.g. 15 June to 31 July)

## Turn 3

**User:** 20 June to 15 July

**Intent:** `provide_info` · **Action:** `SUGGEST`

**Bot:**

Here are the best planting windows for **maize** in **Karnataka**:

**1. Kharif season**
- Best (optimal): 20 Jun 2027 – 10 Jul 2027 (21 days)
- Also acceptable: 11 Jul 2027 – 15 Jul 2027 (5 days)
- Estimated harvest: 28 Sep 2027 – 23 Oct 2027
- Note: Sow after soil is wetted by early rains.

Ask 'why?' or 'when will I harvest?', or change any detail.

_Based on a sample calendar – please verify with your local agriculture office._
