---
doc_id: GUIDE-002
title: Chargeback Reason Code Guide
access_groups: [support, finance, legal]
---
> ILLUSTRATIVE: fictional internal document created for a portfolio project. Reason-code groupings are simplified.

# Chargeback Reason Code Guide

## Fraud reason codes
Fraud disputes claim the cardholder did not authorise the transaction. Best evidence: 3-D Secure authentication results, device fingerprint, IP address history, and prior undisputed transactions from the same card and device.

## Product not received
The cardholder says goods or services were not delivered. Best evidence: carrier tracking with delivery confirmation, signed proof of delivery, or service usage logs showing the customer used the service after the purchase date.

## Duplicate processing
The cardholder says they were charged twice for one purchase. First check whether two separate transactions really exist. A common root cause is one customer appearing under two customer ids, which makes two legitimate charges look like a duplicate or makes a payment get applied to the wrong transaction. See the Customer Identity Matching Runbook.

## Credit not processed
The cardholder says a promised refund was never issued. Best evidence: refund confirmation with the refund transaction id and the date it was sent to the acquirer.

## Subscription cancelled
The cardholder says they cancelled a recurring charge. Best evidence: cancellation policy shown at checkout, the account activity log, and the absence of a cancellation request before the billing date.
