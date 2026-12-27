# Spam filter audit

`eval/spam_audit.py` sampled 50 pages the filter flagged and 50 it kept from
crawl run 6, one page per site. Claude labelled each from URL, title and text
alone, without seeing the score: small web, not small web, or unsure.

| | small web | not small web | unsure |
|---|---|---|---|
| flagged, seed sites (20) | 17 | 0 | 3 |
| flagged, sites found through links (30) | 8 | 20 | 2 |
| kept (50) | 46 | 3 | 1 |

What changed because of it
- On seed sites, which people already reviewed for Kagi's list, every flagged
  page was a personal site; most were blogs that carry AdSense. The score is no
  longer applied to seed sites at all.
- On sites found through links the filter is right about 7 times in 10 (20 of
  28 decided cases), catching news outlets, platforms and company sites. It
  stays on there.
- Of the pages kept, 3 of 50 were not small web: two company pages and a
  nonprofit, all found through links.

Earlier, a look at 40 flagged pages from run 4 found two rules misfiring on
personal blogs: `tag=` in tag links read as Amazon affiliate links, and
analytics trackers counted like ad networks. Both were fixed before run 6.
