---
id: CTF
title: Card Testing Playbook
clearance: analyst
---
## Recognising card testing
Criminals check whether stolen card numbers work by sending a run of very small online payments, often to one merchant within minutes. Three or more payments under 5 dollars inside an hour from a new device is a strong indicator.

## Stopping the run
Block the card as soon as testing is confirmed, because a large purchase usually follows. Blocking needs approval from a senior analyst. Do not wait for the large purchase to appear.

## Informing the merchant
Tell the acquiring bank which merchant was used so that it can add rate limits or a challenge at checkout. Share the time window and the number of attempts, never full card numbers.

## Harmless small payments
App stores, parking and subscription trials create clusters of small charges. If the device has been on the profile for some time, treat the cluster as probably genuine and use step-up authentication.
