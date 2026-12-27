# Relevance judging guidelines

Each query has a one-sentence description of what a relevant page is. For every
pooled page the judge sees the URL, title and the first 900 characters of the
page text, in random order, without knowing which system returned it or at
what rank.

| grade | meaning |
|---|---|
| 2 | Highly relevant: the page is mainly about the topic in the description and a reader asking the query would be glad to land on it. |
| 1 | Partly relevant: the page treats the topic in a real way but is not mainly about it (a section of a longer post, a home page listing several posts on the topic, a short note). |
| 0 | Not relevant: the words match but the topic does not, the topic is only mentioned in passing, or the page is a navigation, tag or error page. |

Rules
- Judge the page, not the site: a programming blog's post about bread is judged on bread.
- A home page or index page counts as 1 at most, and only if most of what it lists is on topic.
- Do not reward length or polish; a short, specific post on the topic can be a 2.
- When the shown text is too short to tell, judge from title and text only; do not guess at content not shown.

Who judged
The judgments in `qrels.tsv` were made by Claude (Anthropic's model), acting as a
single annotator under these guidelines, reading the same title and text shown
above. That is cheaper than human judging and repeatable, but it is one
annotator with its own biases, and no second judge measured agreement. Treat the
absolute numbers as indicative and the comparisons between systems, which share
the same judge, as the more reliable result. Spot checks are welcome: every
judgment is a line in `qrels.tsv`.
