"""Point-in-time monthly inputs for forward inference. No changes to training data."""
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
import logging
import re
from urllib.request import Request, urlopen

DAY = timedelta(days=1)
URLS = {
    'fed': 'https://markets.newyorkfed.org/api/rates/unsecured/effr/last/90.json',
    'unemployment': 'https://api.bls.gov/publicAPI/v2/timeseries/data/LNS14000000',
}
COLUMNS = {'fed': 'fed_funds_rate', 'unemployment': 'unemployment_rate'}


def download(name):
    request = Request(URLS[name], headers={'User-Agent': 'AlphaTiming/1.0 (market research)'})
    with urlopen(request, timeout=15) as response:
        return json.loads(response.read(1000000))


def business_day(d):
    # NY Fed offices observe Sunday holidays on Monday, not Saturdays on Friday.
    fixed = {(1,1), (6,19), (7,4), (11,11), (12,25)}
    if d.weekday() >= 5 or (d.month,d.day) in fixed:
        return False
    if d.weekday() == 0:
        prev = d - DAY
        if (prev.month,prev.day) in fixed:
            return False
        if d.month in (1,2) and 15 <= d.day <= 21:
            return False
        if (d.month == 5 and d.day >= 25) or (d.month == 9 and d.day <= 7) or (d.month == 10 and 8 <= d.day <= 14):
            return False
    return not (d.weekday() == 3 and d.month == 11 and 22 <= d.day <= 28)


def validate(name, record, today):
    month = date.fromisoformat(record['month']+'-01')
    value = record['value']
    low, high = (-5,50) if name == 'fed' else (0,100)
    if (month >= today.replace(day=1) or (today-month).days > 75 or
            type(value) not in (float,int) or not low <= value <= high):
        raise ValueError('Invalid or expired '+name)
    return record


def funds(raw, today):
    # Use only a completed month, carrying the prior rate on non-business days.
    rates = {}
    for row in raw['refRates']:
        d = date.fromisoformat(row['effectiveDate'])
        v = row['percentRate']
        if d in rates or row['type'] != 'EFFR' or type(v) not in (int,float) or not -5 <= v <= 50:
            raise ValueError('Invalid EFFR data')
        rates[d] = Decimal(str(v))
    end = today.replace(day=1)
    start = (end-DAY).replace(day=1)
    d = start
    while not business_day(d):
        d -= DAY
    values = []
    while d < end:
        if d in rates:
            rate = rates[d]
        elif business_day(d):
            raise ValueError('Missing EFFR on '+str(d))
        if d >= start:
            values.append(rate)
        d += DAY
    value = (sum(values)/len(values)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    return validate('fed', dict(month=str(start)[:7], value=float(value)), today)


def unemployment(raw, today):
    series, = raw['Results']['series']
    if raw['status'] != 'REQUEST_SUCCEEDED' or series['seriesID'] != 'LNS14000000':
        raise ValueError('Invalid BLS response')
    rows = [r for r in series['data'] if re.fullmatch('M(0[1-9]|1[0-2])', r['period'])]
    row = max(rows, key=lambda r: (r['year'],r['period']))
    month = row['year']+'-'+row['period'][1:]
    return validate('unemployment', dict(month=month, value=float(row['value'])), today)


def refresh(previous, today, fetch=download):
    """Persist only changes. Revisions take effect prospectively, never retroactively."""
    history = list(previous['history']) if previous else []
    if previous and previous['checked_on'] > str(today):
        raise ValueError('Clock moved backwards')
    prior = history[-1] if history else {}
    new = {'effective': str(today+DAY)}
    cached = []
    for name, parse in [('fed',funds), ('unemployment',unemployment)]:
        try:
            record = parse(fetch(name), today)
            if name in prior and record['month'] < prior[name]['month']:
                raise ValueError('Regressed month')
        except (OSError, KeyError, IndexError, TypeError, ValueError) as error:
            if name not in prior:
                raise ValueError('No initial '+name) from error
            record = validate(name, prior[name], today)
            cached.append(name)
            logging.warning('%s unavailable (%s), using %s', name, type(error).__name__, record['month'])
        new[name] = record
    if any(new[k] != prior.get(k) for k in COLUMNS):
        if prior.get('effective') == new['effective']:
            history.pop()
        history.append(new)
    return dict(checked_on=str(today), cached=cached, history=history)


def apply_monthly(frame, state):
    for entry in state['history']:
        for name, column in COLUMNS.items():
            frame.loc[entry['effective']:, column] = entry[name]['value']
