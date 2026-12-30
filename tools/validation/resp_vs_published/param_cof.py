"""Runs ONLY molechestra's cofactor parameterisation (s06_param.param_cofactor)
on a work dir where 'separate' has already run. Same code as 'molechestra param',
without the ligand. Usage: python param_cof.py param -o DIR --structure X.cif ...
"""
import sys
import time
from pathlib import Path

from molechestra import s06_param
from molechestra.cli import make_ctx, build_parser
from molechestra.shell import setup_logging

args = build_parser().parse_args(sys.argv[1:])
work = Path(args.output)
setup_logging(work, "paramcof", verbose=args.verbose, quiet=args.quiet)
ctx = make_ctx(args)
t0 = time.time()
s06_param.param_cofactor(ctx)
print(f"param_cofactor OK in {time.time() - t0:.0f} s")
