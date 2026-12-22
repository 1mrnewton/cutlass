# Security

Cutlass opens media files and projects made by other people, so a file that can harm the person who opens it is a serious bug. Thank you for looking for them.

## Report it in private

Please do not open a public issue for a security problem.

- **On GitHub:** [report a vulnerability](https://github.com/1mrnewton/cutlass/security/advisories/new). Only you and the maintainer can see it.
- **By email:** [founder@1mrnewton.com](mailto:founder@1mrnewton.com).

Tell us:

- the Cutlass version, and the system you ran it on
- the steps, and the file or project that shows the problem
- what an attacker could do with it

Cutlass has one maintainer, so an answer can take a few days. If a week passes with no reply, send the report again by email. Once the problem is confirmed, we fix it, publish a release, and then describe it in public. You are credited if you want to be.

## Which versions get fixes

Only the [latest release](https://github.com/1mrnewton/cutlass/releases/latest). Fixes go into a new release, not into older ones.

## What counts

- A media file, font, LUT, template or project that runs code, reads or writes files it should not, or corrupts memory.
- The assistant, `cutlass mcp`, or an MCP server doing something you did not allow, or sending your data somewhere without asking.
- An API key kept in Cutlass being exposed.
- An update or a download that is accepted when it should have been refused.

A file that only makes Cutlass close, hang or use too much memory can go on the public [bug form](https://github.com/1mrnewton/cutlass/issues/new/choose), unless you think it can be taken further.

## Please do not

Test on other people's devices, projects or accounts, or on the servers behind Cutlass's website and downloads.
