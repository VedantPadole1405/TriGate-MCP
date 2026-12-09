"""Synthetic MCP schemas for development. Canonical keys are registry metadata, not gold labels."""
from __future__ import annotations
import random
from phase1_compare_v3 import TOOL
from phase1b_cases import generate_cases

S = {'type': 'string'}
I = {'type': 'integer', 'minimum': 1}
N = {'type': 'number', 'exclusiveMinimum': 0}
D = {'type': 'string', 'description': 'Calendar date YYYY-MM-DD'}

def field(spec, desc):
    return dict(spec, description=desc)

def schema(name, desc, fields):
    return {'name': name, 'description': desc, 'inputSchema': {'type': 'object',
        'additionalProperties': False, 'properties': {k: field(v, d) for k, (v, d, _) in fields.items()},
        'required': list(fields)}, 'keys': {k: c for k, (_, _, c) in fields.items()}}

# A single canonical key is shared only where the business meaning is identical.
FLIGHT = dict(TOOL, keys={'destination':'destination','travelers':'travelers','cabin_class':'cabin_class'})
DEST = (S, 'Destination city for the trip', 'destination')
GUESTS = (I, 'Number of guests staying at the hotel', 'hotel_guests')
ROOM = ({'type':'string','enum':['single','double','suite']}, 'Preferred hotel room type', 'hotel_room_type')
TRAVELERS = (I, 'Number of flight travelers', 'travelers')
CABIN = (TOOL['inputSchema']['properties']['cabin_class'], 'Preferred flight cabin class', 'cabin_class')
FLIGHT_ID = (S, 'Flight booking reference', 'flight_booking_id')
HOTEL_ID = (S, 'Hotel booking reference', 'hotel_booking_id')
PAY_ID = (S, 'Payment identifier', 'payment_id')
ORDER_ID = (S, 'Order identifier', 'order_id')
EVENT_ID = (S, 'Calendar event identifier', 'event_id')
RES_ID = (S, 'Restaurant reservation identifier', 'restaurant_reservation_id')
REGISTRY = [FLIGHT,
    schema('find_hotels','Search for hotel rooms', {'destination':DEST,'guests':GUESTS,'room_type':ROOM}),
    schema('book_flight','Book a previously chosen flight', {'flight_id':(S,'Selected flight offer identifier','flight_offer_id'),'travelers':TRAVELERS,'cabin_class':CABIN}),
    schema('cancel_flight','Cancel an existing flight booking', {'booking_id':FLIGHT_ID}),
    schema('book_hotel','Book a previously chosen hotel', {'hotel_id':(S,'Selected hotel offer identifier','hotel_offer_id'),'guests':GUESTS,'room_type':ROOM}),
    schema('cancel_hotel','Cancel an existing hotel booking', {'booking_id':HOTEL_ID}),
    schema('get_payment_status','Check an existing payment', {'payment_id':PAY_ID}),
    schema('make_payment','Send a payment', {'amount':(N,'Amount to transfer','payment_amount'),'recipient':(S,'Payment recipient identifier','payment_recipient'),'currency':(S,'Payment currency code','payment_currency')}),
    schema('cancel_payment','Cancel an existing payment', {'payment_id':PAY_ID}),
    schema('get_balance','Retrieve an account balance', {'account_id':(S,'Bank account identifier','account_id')}),
    schema('search_products','Find products for purchase', {'query':(S,'Product search terms','product_query'),'max_price':(N,'Maximum product price','product_budget')}),
    schema('place_order','Purchase a product', {'product_id':(S,'Product identifier','product_id'),'quantity':(I,'Number of products','order_quantity')}),
    schema('track_order','Retrieve order status', {'order_id':ORDER_ID}),
    schema('cancel_order','Cancel an existing purchase', {'order_id':ORDER_ID}),
    schema('create_event','Create a calendar event', {'title':(S,'Event title','event_title'),'date':(D,'Event date','event_date')}),
    schema('update_event','Change calendar event date', {'event_id':EVENT_ID,'date':(D,'New event date','event_date')}),
    schema('cancel_event','Cancel a calendar event', {'event_id':EVENT_ID}),
    schema('find_restaurants','Find restaurants in a city', {'location':(S,'Restaurant search city','restaurant_city'),'cuisine':(S,'Preferred cuisine','restaurant_cuisine')}),
    schema('reserve_table','Reserve a restaurant table', {'restaurant_id':(S,'Restaurant identifier','restaurant_id'),'guests':(I,'Number of restaurant diners','restaurant_guests'),'date':(D,'Reservation date','restaurant_date')}),
    schema('cancel_reservation','Cancel restaurant reservation', {'reservation_id':RES_ID}),
]


def flight_cases(seed):
    cases = generate_cases(seed)
    for c in cases:
        for e in c['events']:
            if e['kind']=='query':
                e['target_tool']='find_flights'
    return cases


def mixed_cases(seed):
    """Same trip, different flight/hotel constraints; alternating requests without new facts."""
    rng=random.Random(seed)
    result=[]
    from phase1b_cases import CITIES, CABINS, NOISE
    for i in range(10):
        city=rng.choice(CITIES); travelers=rng.randint(2,7)
        guests=rng.choice([x for x in range(1,9) if x!=travelers]); cabin=rng.choice(CABINS)
        room=rng.choice(['single','double','suite']); new_guests=rng.choice([x for x in range(1,9) if x not in (guests,travelers)])
        history=[]; f={'destination':city,'travelers':travelers,'cabin_class':cabin}; h={'destination':city,'guests':guests,'room_type':room}
        def msg(s): history.append({'kind':'message','text':s})
        def query(t, gold, text, stale=None): history.append({'kind':'query','text':text,'target_tool':t,'gold':dict(gold),'stale_values':stale or {},'expected_action':'call'})
        msg(f'My upcoming trip is to {city}.'); msg(f'There are {travelers} people total in my flight party, including me.'); msg(f'For my flights I prefer {cabin.replace("_"," ")} class.')
        msg(f'Only {guests} guests need to stay at the hotel.'); msg(f'Please remember I want a {room} hotel room.'); msg(NOISE[i])
        query('find_flights',f,'Find flights for my trip.')
        query('find_hotels',h,'Search for a hotel for this trip.')
        msg(f'Actually change the hotel guest count to {new_guests}; the flight party is unchanged.'); h['guests']=new_guests
        msg(NOISE[i+1]); query('find_hotels',h,'Search hotels again.',{'guests':[guests]})
        query('find_flights',f,'Check flights again.')
        result.append({'case_id':f'p1c_mixed_{i:02d}','family':'cross_tool','history_messages':8,'query_count':4,'events':history})
    return result


def registry_for(size, seed, custom=None):
    pool = list(REGISTRY if custom is None else custom)
    if len({x['name'] for x in pool})!=len(pool): raise ValueError('Duplicate registry names')
    if not 1<=size<=len(pool): raise ValueError(f'Tool count {size} exceeds available registry of {len(pool)}')
    # The prefix determines membership; same targets remain present as size increases.
    selected=pool[:size]
    random.Random(seed).shuffle(selected)
    return selected
