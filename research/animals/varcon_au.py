"""Build varcon_au.tsv, the US to Australian spelling list dialect.py uses, from VarCon.

    python -I research/animals/varcon_au.py artifacts/varcon/varcon.txt

VarCon (http://wordlist.aspell.net/varcon/, the 2020.12.07 release) gives the preferred American,
British, Canadian and Australian spelling of each word, sense by sense. A US word goes in the
list only when it is spelt one Australian way in every sense VarCon lists: "meter" (a measuring
device, still "meter") and "metre" (the unit) means "meter" is left alone, as are tire/tyre,
check/cheque, curb/kerb, story/storey and program/programme. Those need the sentence to decide.

Words whose American spelling VarCon marks as equally good there (among/amongst,
learned/learnt, spelled/spelt) are left out too: Australians write both.

Only words at SCOWL level 70 or below are kept, those in an ordinary dictionary. Rarer ones
include clashes like eric/aeric, which would rename every lowercase Eric.
"""
import collections
import os
import re
import sys

MAX_LEVEL = 70
# VarCon's words of four letters or fewer include fragments and abbreviations that match ordinary
# text (et becomes aet, so "et al." would too; cer, ier, eq, pe). Short words come only from this
# checked list.
SHORT_OK = {"ax", "balk", "calk", "cozy", "czar", "fogy", "heme", "meow", "mold", "molt", "myna",
            "odor", "plow", "whir", "whiz"}

NOTICE = """# US to Australian spellings, derived from VarCon 2020.12.07 by varcon_au.py.
#
# Copyright 2000-2019 by Kevin Atkinson
#
# Permission to use, copy, modify, distribute and sell this array, the
# associated software, and its documentation for any purpose is hereby
# granted without fee, provided that the above copyright notice appears
# in all copies and that both that copyright notice and this permission
# notice appear in supporting documentation. Kevin Atkinson makes no
# representations about the suitability of this array for any
# purpose. It is provided "as is" without express or implied warranty.
#
# Copyright 2016 by Benjamin Titze
#
# Permission to use, copy, modify, distribute and sell this array, the
# associated software, and its documentation for any purpose is hereby
# granted without fee, provided that the above copyright notice appears
# in all copies and that both that copyright notice and this permission
# notice appear in supporting documentation. Benjamin Titze makes no
# representations about the suitability of this array for any
# purpose. It is provided "as is" without express or implied warranty.
#
# Since the original words lists come from the Ispell distribution:
#
# Copyright 1993, Geoff Kuenning, Granada Hills, CA
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. All modifications to the source code must be clearly marked as
#    such.  Binary redistributions based on modified source code
#    must be clearly marked as modified versions in the documentation
#    and/or other materials provided with the distribution.
# (clause 4 removed with permission from Geoff Kuenning)
# 5. The name of Geoff Kuenning may not be used to endorse or promote
#    products derived from this software without specific prior
#    written permission.
#
# THIS SOFTWARE IS PROVIDED BY GEOFF KUENNING AND CONTRIBUTORS ``AS IS'' AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED.  IN NO EVENT SHALL GEOFF KUENNING OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
# OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
# OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
# SUCH DAMAGE.
#
# Modified: only the American and Australian columns are kept, possessives are dropped, words
# whose American spelling is marked equal for Australia (or Britain) are left out, words of
# four letters or fewer are kept only from a checked list, and
# words spelt more than one Australian way across their senses are left out, as are words
# above SCOWL level 70.
#
# us<TAB>au
"""


def forms(line):
    """The preferred US and Australian spellings on one VarCon line, or None."""
    line = line.split(" | ")[0].strip()          # drop the sense note and column number
    parts = []
    for p in line.split(" / "):
        tags, word = p.split(": ", 1)
        parts.append((tags.split(), word.strip()))
    has = {t[0] for tags, _ in parts for t in tags}
    au_tag = "D" if "D" in has else "B"            # no D tags: British "ise" implies Australian
    us = [(tags, w) for tags, w in parts if "A" in tags]
    au = [w for tags, w in parts if au_tag in tags]
    if not us or not au:
        return None
    if au_tag + "." in us[0][0]:                  # equally good in Australia: among, learned
        return us[0][1], us[0][1]
    return us[0][1], au[0]


def main():
    src = sys.argv[1]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "varcon_au.tsv")
    senses = collections.defaultdict(set)
    level, rare = 99, set()
    for line in open(src, encoding="latin-1"):
        if line.startswith("#"):
            m = re.search(r"\(level (\d+)\)", line)
            level = int(m.group(1)) if m else 99
            continue
        if not line.strip():
            continue
        f = forms(line)
        if f and level > MAX_LEVEL:
            rare.add(f[0])
            continue
        if f and "'" not in f[0]:
            senses[f[0]].add(f[1])
    pairs = sorted((us, next(iter(au))) for us, au in senses.items()
                   if len(au) == 1 and us not in au and us not in rare
                   and (len(us) > 4 or us in SHORT_OK))
    mixed = sorted(us for us, au in senses.items() if len(au) > 1)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(NOTICE)
        for us, au in pairs:
            fh.write(f"{us}\t{au}\n")
    print(f"{len(pairs)} pairs to {out}; {len(mixed)} words left alone, spelt differently by sense, "
          f"such as {', '.join(mixed[:12])}")


if __name__ == "__main__":
    main()
