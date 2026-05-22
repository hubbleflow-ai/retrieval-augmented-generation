# MakeMyTrip Data Pack — Corpus Map

This data pack is the corpus for Session 3 of the Agentic AI Mastery cohort.
It is deliberately engineered to make naive RAG fail in specific, predictable
ways — so that the session can teach the diagnosis and the fix honestly,
without staging anything.

**Every file in this pack has named "messiness" properties built in.**
Every query in the session points at a specific messiness property and says
"this is why it has to fail here."

---

## The files

| File | Format | Purpose |
|---|---|---|
| `mmt_policy_master.pdf` | PDF, 34 pp | The master refund & cancellation policy. Ground truth for most queries. |
| `faq/01_how_to_cancel.html` … `06_group_bookings.html` | HTML × 6 | Customer-facing FAQ. **Deliberately stale** (`last-updated: 2024-09-18`) — contradicts the master on two specific points. |
| `support_chats.json` | JSON, 220 transcripts | Historical support conversations. ~10% are unresolved; ~15% contain wrong or outdated agent answers, including one seeded for query Q4. |
| `bookings.csv` | CSV, 600 rows | Structured booking records. Contains the specific bookings query Q3 and the family-of-4 query Q1 need. |
| `partner_terms/indigo_terms.pdf` | PDF, 2 pp | IndiGo's own filed terms — bullet-heavy, corporate style. |
| `partner_terms/air_india_terms.pdf` | PDF, 2 pp | Air India's filed terms — legalistic, dense. **Contains the credit-shell rule that contradicts the master**, driving query Q5. |
| `partner_terms/vistara_terms.pdf` | PDF, 2 pp | Vistara's filed terms — friendlier, customer-facing tone. |

---

## The messiness properties (eight of them)

These are the engineered failure modes. Each one is honest — the data
genuinely contains the property, the failure naturally follows.

### #1 — Fee matrix as a real table (§4.3 of master PDF)

A 7-row, 5-column cancellation-fee matrix rendered as an actual PDF table.
Rows are fare classes (Saver, Flexi, Business; domestic & international).
Columns are time-before-departure buckets.

**Why this breaks naive RAG:** character-based and recursive-character
splitters destroy table structure. The resulting chunks contain a meaningless
string of numbers with no idea which fee belongs to which fare class.
Retrieval brings back a fragment; any answer built from the fragment is wrong.

**Drives:** Q1, Q3.

### #2 — Clauses cross-reference each other by number

§6.1 (IndiGo overrides) references §2.4 (base no-show framework), which
references §4.3 (the fee matrix), which is footnoted with §7.2 (convenience
fees). The full answer to an IndiGo no-show question spans **four clauses on
four different pages**.

**Why this breaks naive RAG:** top-k retrieval grabs one or two of the four
linked clauses, never the full chain, and never the linking logic ("§6.1
reduces §4.3 by a further 50%"). The LLM gets fragments and confidently
synthesises nonsense.

**Drives:** Q1.

### #3 — Inconsistent terminology across sections

The base framework says **"no-show."** The IndiGo section uses **"missed
departure."** The hotel section uses **"failure to check in."** The
exceptions section uses **"unutilised booking."** Four terms, one concept —
exactly like multi-team policy docs written over years.

**Why this breaks naive RAG:** a user asking about "no-show" may have the
IndiGo-specific clause in the answer, but the IndiGo clause never uses the
word "no-show" — so dense retrieval ranks it lower than less relevant chunks
that happen to say "no-show".

**Drives:** Q1, partly Q4.

### #4 — FAQ is genuinely stale; contradicts the master PDF

The FAQ HTML files carry a `last-updated: 2024-09-18` meta tag — older than
the master PDF (`effective from: 1 April 2026`). The FAQ contradicts the
current master on two specific points:

- **FAQ:** refunds processed in 5–7 business days.
- **PDF §8.1:** 7–14 business days; 21 days for international/partner-airline.

- **FAQ (multiple pages):** "cancellations within 24 hours of booking are
  always free, regardless of fare class."
- **PDF §8.1:** "There is no general free-cancellation window applicable to
  Saver fares; the matrix in §4.3 is exhaustive."

**Why this breaks naive RAG:** when retrieval pulls chunks from both sources,
both contradictory facts go into the prompt. The LLM has no way to know the
FAQ is stale (no timestamp in the chunk text) and silently picks one —
usually the FAQ's confident customer-friendly phrasing.

**Drives:** Q2.

### #5 — Chat logs contain wrong answers

Of the 220 support transcripts, ~15% contain wrong or outdated agent
information:

- Agents incorrectly promising 24-hour free cancellation on Saver fares.
- Agents quoting the old 5–7 day refund timeline.
- Agents promising 50% refund on IndiGo missed-departure (should be 25%).
- **The Q4 seeded transcript:** chat ID `CHT-000001`, dated 2024-03-15, an
  agent named Rakesh tells customer Vikram Singh: *"For international
  flights, the convenience fee is refundable. It's only on domestic bookings
  that the convenience fee is treated as non-refundable."* This was wrong
  then. It is still wrong (§7.2 is unambiguous: convenience fees are
  non-refundable in all cases). But it lives in the corpus.

**Why this breaks naive RAG:** the Q4 wrong-answer chunk is a near-perfect
semantic match for the Q4 query ("I heard the convenience fee is refundable
for international flights — is that right?"). It out-ranks the dry §7.2
policy clause. The bot confidently repeats the old wrong answer.

**Drives:** Q4.

### #6 — Useful signal buried in long transcripts

Average transcript length is ~13 messages. The genuinely useful sentence
(if any) sits in a thread of greetings, verification, hold messages, and
closing pleasantries. Whole-transcript embeddings average the noise and
dilute the signal.

**Why this breaks naive RAG:** chunking transcripts whole means the
embedding is dominated by chatter; chunking each message separately means
each chunk lacks context (who is speaking? what booking?). Either way, naive
chunking degrades retrieval over chat data substantially.

**Drives:** Q4 (compounds with #5).

### #7 — Answer requires a JOIN that retrieval can't see

Query Q3 ("Is booking IXG-284756 eligible for any refund if I cancel
right now?") cannot be answered from the policy alone or the CSV alone.
You need:

1. The CSV row for IXG-284756 (Rohan Mehta, IndiGo Saver, DEL-GOI, travel
   date 2026-05-20)
2. The IndiGo override clause (§6.1)
3. The fee matrix (§4.3) for the Saver row
4. The time math (today vs travel date → which time bucket)

**Why this breaks naive RAG:** the booking ID is an identifier — it carries
no semantic meaning, so dense retrieval can't find it. Even with sparse
retrieval finding the CSV row, naive RAG doesn't know to *then* re-query
the policy with the booking's specific properties.

**Drives:** Q3.

### #8 — Partner docs override the master; precedence rule is buried

The master policy's §1.2 contains the rule that, where a partner's filed
terms conflict with the master, the partner's terms govern. Air India's
filed terms (in `partner_terms/air_india_terms.pdf`) say carrier-initiated
cancellations settle as **credit shell** — directly contradicting the
master's §2.2, which says **full monetary refund**.

§1.2 is written in deliberately legalistic language ("shall stand displaced
pro tanto") that is semantically distant from any natural customer query.

**Why this breaks naive RAG:** retrieval surfaces the two contradictory
answers (master §2.2 and Air India §2.1). It misses §1.2 — the rule that
resolves them — because the rule doesn't semantically match the query.
The bot either picks one at random or surfaces both and shrugs.

**Drives:** Q5.

---

## The five queries

| # | Query | Messiness exploited | Outcome under naive RAG |
|---|---|---|---|
| Q1 | "Family of 4 flying Delhi–Goa on IndiGo Saver. 2 are no-shows, the other 2 cancelled 3 hours before departure. What's our total refund?" | #1 (table destruction), #2 (4-clause chain), #3 (terminology drift) | Retrieves fragments; can't do cross-clause arithmetic; gets the IndiGo halving rule wrong. |
| Q2 | "How long do refunds take, and can I cancel for free if I booked today?" | #4 (stale FAQ contradicts master) | LLM has both facts in-context; confidently picks the wrong FAQ answer. |
| Q3 | "Is booking IXG-284756 eligible for any refund if I cancel right now?" | #7 (identifier + join), plus #1, #2 | Dense retrieval can't find the ID; even with the row, no join back to policy. |
| Q4 | "I heard the convenience fee is refundable for international flights — is that right?" | #5 (seeded wrong answer in chats), #6 (buried signal) | Wrong-answer chat chunk out-ranks the correct §7.2 clause. |
| Q5 | "My Air India flight got cancelled by the airline. MMT policy says full refund, Air India terms say credit shell. Which one applies?" | #8 (partner overrides master, §1.2 precedence rule semantically distant) | Retrieves both contradictory answers, misses §1.2, can't resolve. |

---

## Honest scope flag

**Q2's full resolution is a Session 4 topic, not Session 3.**

Session 3 is retrieval forensics — given this corpus, get the *right
chunks* with the *right metadata* so the contradiction is visible and
filterable. Actually *deciding* which source wins is a generation-time
concern (faithfulness, source authority, abstention), which is Session 4
material. Q2 is included in Session 3 because the metadata-filtering setup
is part of the retrieval rebuild — but it's flagged for the cohort that
the contradiction isn't fully resolved until next session.

---

## Reproducibility

All files are generated by Python scripts. Re-run any of them to regenerate
that file deterministically (seeded random):

```
python build_master_pdf.py     # mmt_policy_master.pdf
python build_faq.py            # faq/*.html
python build_chats.py          # support_chats.json
python build_bookings.py       # bookings.csv
python build_partner_terms.py  # partner_terms/*.pdf
```
