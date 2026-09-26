# Security Policy

## Supported versions

Security fixes are applied to the latest released version and the current
development branch. Older research snapshots may not receive backports.

## Reporting a vulnerability

Please do not disclose a suspected vulnerability in a public issue. Use the
repository hosting service's private security-reporting channel, or contact the
maintainers privately through the contact information associated with the
LoDiQ paper or repository.

Include the affected version or commit, platform, reproduction steps, expected
impact, and any proposed mitigation. Avoid attaching private model weights,
tokens, credentials, or proprietary datasets. The maintainers will acknowledge
the report, investigate it, and coordinate disclosure after a fix is available.

## Safe use

Model checkpoints and Transformers `trust_remote_code` content can execute
code supplied by a third party. Only load artifacts from sources you trust.
Native CUDA extensions run in the host process and should be rebuilt from this
source tree with a verified CUDA, PyTorch, compiler, and CUTLASS toolchain.
