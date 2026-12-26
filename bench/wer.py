#!/usr/bin/env python3
"""Word error rate. usage: wer.py refs.tsv hyps.txt   (tsv: file<TAB>reference, hyps: one line per file, same order)"""
import re
import sys
import unicodedata


def words(s):
    s = unicodedata.normalize("NFC", s.lower()).replace("’", "'")
    return re.sub(r"[^\w' ]+", " ", s).split()


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def main():
    refs = [line.rstrip("\n").split("\t")[1] for line in open(sys.argv[1], encoding="utf-8")]
    hyps = open(sys.argv[2], encoding="utf-8").read().split("\n")[: len(refs)]
    err = sum(edits(words(r), words(h)) for r, h in zip(refs, hyps))
    n = sum(len(words(r)) for r in refs)
    print(f"WER {100 * err / n:.2f}%  ({err}/{n} words, {len(refs)} files)")


if __name__ == "__main__":
    main()
