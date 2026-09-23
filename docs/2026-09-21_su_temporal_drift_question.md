# Open question for Marine: temporal drift in SU station-days

*2026-09-21, Akash. Not a finding — a design question raised while reading
issues #53–#61. Nothing here has been measured.*

## The question

The SU evaluation splits station-days into train / mining / development /
calibration / sealed acceptance roles (#54, #57). As far as I can tell those
roles are assigned by station and event family, not by **era**. If days are
drawn from the same year range for every role, then a model tuned on one
period is also calibrated and accepted on that period, and slow environmental
change is invisible to the protocol.

For surface events specifically the source environment is not stationary:

- glacier retreat changes both the source population and its location
- snowpack and seasonal streamflow change the background noise
- vegetation, road cuts and post-eruption deposits change site response
- station siting and enclosures degrade over a decade

An earthquake picker can largely ignore this. A surface-event picker probably
cannot, because the thing being detected is itself produced by the changing
environment.

## Why the current controls may not cover it

`#57` already requires results reported per process / noise / instrument /
**year**, which would expose a drift *after the fact*. `#56` pins the response
epoch, so an instrument swap is handled. Neither one **tests** for drift: the
operating point is still frozen on calibration days that sit in the same era
as training, so a degradation in later years would be reported but not
guarded against.

## Evidence that the span is long enough to matter

Curated surface traces in `common_dataset.csv` span 2002–2021, unevenly:

| period | traces |
|---|---|
| 2002–2005 | 1,495 |
| 2006–2010 | 726 |
| 2011–2015 | 2,818 |
| 2016–2021 | 2,435 |

Twenty years at Rainier and St. Helens is long enough for real glacier and
site change, and the sampling is lumpy enough that a random day split would
draw most training and most calibration from the same middle years.

## What I would propose

Add a **temporal holdout arm** under SU-06 (#59): hold out the latest years
rather than random station-days, train on the earlier ones, and report the
recall and timing gap between a random split and a chronological split. If
the gap is small, this is closed cheaply and we say so. If it is large, the
acceptance panel in #61 should be drawn from recent data, otherwise the
release number describes a period we are no longer operating in.

This is one controlled change with a predeclared question, which is the form
#59 asks for. It does not affect SU-01–SU-04.

## Open points for Marine

- Are station-day roles intended to be era-stratified, or was that left open?
- Should the sealed acceptance panel (#61) be deliberately drawn from the
  most recent years, to match deployment conditions?
- Is there station metadata recording enclosure/siting changes, or only the
  response epoch?
- Does the same concern apply to the earthquake track (#44), or is it
  specific to surface events?
