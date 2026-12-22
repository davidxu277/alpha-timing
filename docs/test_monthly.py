import unittest
from datetime import date
import pandas as pd
from monthly import refresh, apply_monthly, funds, unemployment

TODAY = date(2026, 12, 21)
DATES = [30,27,25,24,23,20,19,18,17,16,13,12,10,9,6,5,4,3,2]
RATES = {'refRates':[dict(type='EFFR',effectiveDate=f'2026-11-{d:02}',percentRate=3.89 if d==30 else 3.88)
                     for d in DATES]+[dict(type='EFFR',effectiveDate='2026-10-30',percentRate=3.88)]}
def jobs(month='M11', value='4.0'):
    return dict(status='REQUEST_SUCCEEDED', Results=dict(series=[
        dict(seriesID='LNS14000000',data=[dict(year='2026',period=month,value=value)])]))

def fetch(name):
    return RATES if name=='fed' else jobs()

class TestMonthly(unittest.TestCase):
    def test_complete_month_calendar_weighted(self):
        self.assertEqual(funds(RATES,TODAY),dict(month='2026-11',value=3.88))
        rows=RATES['refRates']
        for broken in (rows[1:], rows[:-1], rows+rows[:1], rows[:3]+rows[4:]):
            with self.assertRaises(ValueError): funds({'refRates':broken},TODAY)

    def test_bls(self):
        self.assertEqual(unemployment(jobs(),TODAY),dict(month='2026-11',value=4.0))
        for invalid in [jobs('M12'),jobs('M13'),jobs(value='nan'),jobs(value='-1'),jobs('M06')]:
            with self.assertRaises(ValueError): unemployment(invalid,TODAY)

    def test_cache_and_expiry(self):
        def down(name): raise OSError()
        with self.assertRaises(ValueError): refresh(None,TODAY,down)
        first=refresh(None,TODAY,fetch)
        self.assertEqual(refresh(first,TODAY,fetch),first)
        retry=refresh(first,TODAY,down)
        self.assertEqual(retry['history'],first['history'])
        self.assertEqual(retry['cached'],['fed','unemployment'])
        older=refresh(first,TODAY,lambda k: jobs('M10') if k=='unemployment' else RATES)
        self.assertEqual(older['cached'],['unemployment'])
        with self.assertRaises(ValueError): refresh(first,date(2027,2,1),down)

    def test_new_values_only_apply_after_observation(self):
        first=refresh(None,TODAY,fetch)
        later=refresh(first,date(2026,12,22),lambda k: jobs(value='4.1') if k=='unemployment' else RATES)
        df=pd.DataFrame({'fed_funds_rate':3.72,'unemployment_rate':4.4},index=pd.date_range(TODAY,periods=3))
        apply_monthly(df,later)
        self.assertEqual(df.unemployment_rate.tolist(),[4.4,4.0,4.1])
        self.assertEqual(df.fed_funds_rate.tolist(),[3.72,3.88,3.88])

    def test_same_day_retains_published_signals(self):
        from update_signals import make_payload, TICKERS
        snapshot = {s:dict(as_of='2026-12-21',position=0) for s in TICKERS}
        original = dict(tickers=snapshot,updated_at='old')
        new = {s:dict(as_of='2026-12-21',position=1) for s in TICKERS}
        state = refresh(None,TODAY,fetch)
        self.assertEqual(make_payload(original,new,state),dict(original,monthly=state))
        new['SPY']['as_of']='2026-12-22'
        with self.assertRaises(ValueError): make_payload(original,new,state)
        del new['SPY']
        with self.assertRaises(ValueError): make_payload(original,new,state)

    def test_rolling_chart_keeps_published_decisions_with_adjusted_prices(self):
        from update_signals import make_payload, TICKERS
        old = dict(date='2026-12-21',position=0,regime='Bear',price=100)
        new = dict(date='2026-12-22',position=1,regime='Bull',price=99)
        previous = dict(note='test',tickers={s:dict(as_of=old['date'],history=[old]) for s in TICKERS})
        batch = {s:dict(as_of=new['date'],position=1,prev_position=1,regime='Bull',yhat_5d=.01,advice='HOLD',
                        history=[dict(old,price=98,position=1,regime='Bull'),new]) for s in TICKERS}
        state = refresh(refresh(None,TODAY,fetch),date(2026,12,22),fetch)
        q = make_payload(previous,batch,state)['tickers']['SPY']
        self.assertEqual(q['history'],[dict(old,price=98),new])
        self.assertEqual(q['prev_position'],0)
        self.assertEqual(q['advice'],'BUY')

if __name__=='__main__': unittest.main()
