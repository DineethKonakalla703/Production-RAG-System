# Acme Enterprise API Security Standards

## 1. Transport Security and Cryptography
- **TLS Version**: All external endpoints require TLS 1.3 exclusively. TLS 1.2 and older are deprecated and actively blocked.
- **Data at Rest**: All persistent database tables, object storage buckets, and backups must use AES-256-GCM encryption.
- **Key Rotation**: Master encryption keys are stored in AWS KMS and automatically rotated every 90 days.

## 2. Ingress Rate Limiting & Throttling
Rate limits are enforced at the Envoy API Gateway layer by consumer tier:
- **Tier 1 (Public / Free)**: 100 requests per minute with a burst allowance of 20 requests.
- **Tier 2 (Standard Partner)**: 500 requests per minute with a burst allowance of 50 requests.
- **Tier 3 (Enterprise Dedicated)**: 2000 requests per minute with a burst allowance of 200 requests.
Requests exceeding quota receive HTTP status 429 with a `Retry-After` header.

## 3. CORS and Browser Policies
- Access-Control-Allow-Origin is strictly restricted to subdomains matching `*.acmecloud.com`.
- Preflight `OPTIONS` response headers cache maximum age (`Access-Control-Max-Age`) is set to 86400 seconds (24 hours).
- Credentials mode (`Access-Control-Allow-Credentials`) is allowed only for authenticated dashboard origins.

## 4. Vulnerability Remediation SLAs
- **Critical Severity (CVSS >= 9.0)**: Fix deployed to production within 48 hours.
- **High Severity (CVSS 7.0 - 8.9)**: Fix deployed to production within 14 calendar days.
- **Medium Severity (CVSS 4.0 - 6.9)**: Fix deployed within 30 calendar days.
- **Low Severity (CVSS < 4.0)**: Scheduled in routine quarterly release cycles within 90 days.

## 5. Audit Logging Retention
- Audit logs capturing authentication and administrative changes must be retained for 365 days in immutable WORM storage.
