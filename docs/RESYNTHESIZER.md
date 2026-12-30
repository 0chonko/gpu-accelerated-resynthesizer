# Resynthesizer Plugins for GIMP 3

[![Ubuntu Meson Build](https://github.com/bootchk/resynthesizer/actions/workflows/ubuntu-build.yaml/badge.svg)](https://github.com/bootchk/resynthesizer/actions/workflows/ubuntu-build.yaml)
[![Windows Build](https://github.com/bootchk/resynthesizer/actions/workflows/windows-build.yaml/badge.svg)](https://github.com/bootchk/resynthesizer/actions/workflows/windows-build.yaml)
[![macOS Build](https://github.com/bootchk/resynthesizer/actions/workflows/macos-build.yaml/badge.svg)](https://github.com/bootchk/resynthesizer/actions/workflows/macos-build.yaml)


This is Resynthesizer version 3, for GIMP 3.0 and later, with an optional GPU engine: see [the README](../README.md).

For more general information about the Resynthesizer suite, and for the GIMP 2 version, see the
[original repository](https://github.com/bootchk/resynthesizer).

Version 3.0.1 builds and install localization data (i18n).
A build on the Windows platform that installs i18n might not work.
Since 3.0.1 the build defaults to installing i18n data.

Resynthesizer v3 depends on the GIMP library (typical package name libgimp-3.0-dev.)
The API for the GIMP library is intended to be API stable.
No changes to the GIMP app should affect the Resynthesizer.
The next breaking change to the GIMP API should not come until the next major release of GIMP, v4.0.
But we can't rule out that the GIMP 3.0 API changes, requiring more changes to the Resynthesizer.
And as noted above, release 3.2 of GIMP may trigger a release 3.2 of Resynthesizer for the feature "internationalized."
