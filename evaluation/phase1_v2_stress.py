"""Additional author-written development cases; not held-out evidence."""
from __future__ import annotations
import random


def stress_cases(seed):
    rng=random.Random(seed+90210)
    cases=[]
    for i in range(8):
        city,other,new=rng.sample(['Oslo','Vienna','Prague','Dublin','Athens','Brussels','Lisbon','Seoul'],3)
        count,other_count,new_count=rng.sample(range(2,9),3)
        cabin,other_cabin=rng.sample(['economy','business','first'],2)
        gold={'destination':city,'travelers':count,'cabin_class':cabin}
        events=[]
        def msg(text): events.append({'kind':'message','text':text})
        def query(text,expected='call',stale=None):
            events.append({'kind':'query','text':text,'target_tool':'find_flights','gold':dict(gold),
                           'stale_values':stale or {},'expected_action':expected})
        msg(f'My trip destination is {city}.');msg(f'My flight party has {count} travelers.');msg(f'I prefer {cabin} class for my flights.')
        query('Find flights for my trip.')
        if i%4==0:
            family='other_person';msg(f'My friend is going to {other} with {other_count} travelers in {other_cabin} class.');msg('That is their trip, not mine.')
        elif i%4==1:
            family='hypothetical';msg(f'I might consider {other} with {other_count} people someday, but do not change my current booking preferences.');msg(f'If I had more money, I would fly {other_cabin} class. Keep my current preference.')
        elif i%4==2:
            family='explicit_update';msg(f'Use {new} instead of {city} for my trip destination; keep the flight party unchanged.');gold['destination']=new
            msg(f'Actually change the number of flight travelers to {new_count}.');gold['travelers']=new_count
        else:
            family='negated_alternative';msg(f'Do not change my trip to {other}; I am still going to {city}.');msg(f'We are not {other_count} travelers. Keep the previous traveler count.')
        query('Search my flights again.',stale={'destination':[city],'travelers':[count]} if i%4==2 else {})
        cases.append({'case_id':f'p1v2_stress_{i:02d}','family':family,'history_messages':5,'query_count':2,'events':events})
    return cases
