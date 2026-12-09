# Third-party notices

## ctdcal

The conductivity fits in `src/ctdproc/residual_fit.py` and `src/ctdproc/ctdcalfit_finder.py`
follow the method of ctdcal: the residual of the CTD against the bottle data fitted by a
polynomial in pressure, temperature and conductivity, the sigma-clipping of outliers before
the fit, and the quality flag by residual limits that depend on depth. The code in ctdproc is
an independent re-implementation of that method. It is not affiliated with or endorsed by the
authors of ctdcal.

- Source: https://github.com/SIO-ODF/ctdcal (also published at https://github.com/cchdo/ctdcal)
- Authors listed in its `setup.cfg`: Joseph Gum, Andrew Barna, Michael Kovatch, Aaron Mau,
  Allen Smith

Its licence, reproduced as published in its `LICENSE.md`:

```text
Copyright (c) 2017-2025, The SIO-ODF working group and contributors.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    * Neither the name of the ODP working group nor the
      names of its contributors may be used to endorse or promote products
      derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
