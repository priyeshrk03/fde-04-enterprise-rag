---
doc_id: RUN-004
title: Customer Identity Matching Runbook
access_groups: [support, finance]
---
> ILLUSTRATIVE: fictional internal document created for a portfolio project. Example identifiers are fake.

# Customer Identity Matching Runbook

## Why this matters
The same customer can look different across the payment processor, the ticketing system and the email or chat tools. For example, the payment system may store a card fingerprint and a billing email, the ticketing system may store a support email, and chat may store only a phone number. When agents match on a single attribute, a payment can be pinned to the wrong transaction or the wrong customer account.

## Matching rules
1. Primary key for disputes is the acquirer reference number (ARN) plus the payment system transaction id.
2. Use at least two strong attributes to link a customer across systems: card fingerprint, billing postal code, verified phone number, or verified email.
3. Never link accounts on display name alone.
4. If two customer ids share a card fingerprint, treat them as a possible multi-account customer and flag the ticket with the tag multi-account.

## Resolving a mismatch
When a payment was applied to the wrong transaction, reverse the allocation in the payment system, re-apply it to the transaction identified by the ARN, add a note to both customer records, and notify finance so the ledger can be corrected.

## Escalation
Escalate to the finance reconciliation queue if the mismatch affects a settled payout or if more than one dispute is linked to the same pair of accounts.
