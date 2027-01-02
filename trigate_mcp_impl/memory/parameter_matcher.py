"""Shared provenance check for canonical field matching."""
from core.models import Memory, Field, Context, Policy


def trusted(m: Memory, f: Field, ctx: Context, p: Policy):
    return m.source in f.sources and p.trusted(m,f,ctx)
