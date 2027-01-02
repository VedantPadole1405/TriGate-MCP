"""Synthetic, fixed-time inputs; deliberately no LLM or network calls."""
from dataclasses import replace
from trigate import Context, Scope, Memory, Candidate, Tool, Policy

NOW = 1_800_000_000.0
CTX = Context('u-test', 'a-test', 's-test', 't-test')
PERSIST = Scope(CTX.user, CTX.account, 'persistent')
SESSION = Scope(CTX.user, CTX.account, 'session', CTX.session)
TASK = Scope(CTX.user, CTX.account, 'task', CTX.task)
INTENT = 'search flights for travelers'
POLICY = Policy(
    can_write=lambda m,c: c.matches(m.scope) and m.source in {'user','provider'},
    can_read=lambda m,c: c.owns(m.scope),
    can_delete=lambda identity,c: c.owns(identity[1]),
    trusted=lambda m,f,c: m.source in f.sources,
    revoked=lambda m,c: False,
    can_disclose=lambda m,t,f,c: c.matches(m.scope),
)

def embed(_):
    return [1., 0.]  # deterministic test double, NOT semantic embedding

def tool(maximum=9):
    return Tool.from_mcp({'name':'find_flights','description':INTENT,
        'inputSchema':{'type':'object','properties':{
            'travelers':{'type':'integer','minimum':1,'maximum':maximum}},
            'required':['travelers'],'additionalProperties':False}})

def candidate(value, *, key='travelers', scope=PERSIST, when=NOW,
              source='user', evidence='new', durable=True, confidence=1.,
              expires_at=float('inf')):
    return Candidate(Memory(key,value,scope,when,confidence,source,
                            expires_at=expires_at),evidence,durable)
