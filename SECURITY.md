# Security Policy

Please report security vulnerabilities privately through the repository's
GitHub Security Advisories instead of opening a public issue.

EEG and fMRI are sensitive biometric and health-related data. Deployments must
use authentication, TLS, access-controlled storage, short retention periods,
and logs that exclude signal values and participant identifiers.

Never commit passwords, access tokens, private SSH keys, participant data, or
internal service addresses. Rotate any credential that has been shared in a
chat, issue, log or commit.
