"""地方ワイドと地方本命は見送り、中央の買いは単勝1点。"""
from ev_analysis import apply_recovery_bet_policy


def test_nar_wide_and_honmei_are_skip():
    race = {
        'source': 'nar',
        '投資判定': '買い',
        '投資判定表示': '買い',
        'ワイド判定': '買い候補',
        '馬連判定': '買い候補',
        '推奨券種': 'ワイド',
        '推奨馬券一覧': [{'券種': 'ワイド', '馬番表示': '①-⑤ / ①-⑧'}],
        '本命': 'テスト',
        '本命馬番表示': '①',
    }
    apply_recovery_bet_policy(race)
    assert race['投資判定'] == '見送り'
    assert race['ワイド判定'] == '見送り'
    assert race['馬連判定'] == '見送り'
    assert race['推奨券種'] == '見送り'
    assert race['推奨馬券一覧'] == []


def test_jra_buy_is_single_win():
    race = {
        'source': 'jra',
        '投資判定': '買い',
        'ワイド判定': '買い候補',
        '推奨券種': 'ワイド',
        '本命': 'スマート',
        '本命馬番表示': '⑤',
        '推奨馬券一覧': [{'券種': 'ワイド', '馬番表示': '⑤-⑧ / ⑤-⑩'}],
    }
    apply_recovery_bet_policy(race)
    assert race['投資判定'] == '買い'
    assert race['ワイド判定'] == '見送り'
    assert race['推奨券種'] == '単勝'
    assert len(race['推奨馬券一覧']) == 1
    assert race['推奨馬券一覧'][0]['券種'] == '単勝'
    assert race['推奨馬券一覧'][0]['点数'] == 1
    assert race['推奨馬券一覧'][0]['馬番表示'] == '⑤'


def test_jra_skip_drops_exotic_recommendation():
    race = {
        'source': 'jra',
        '投資判定': '見送り',
        '推奨券種': '馬連',
        '推奨馬券一覧': [
            {'券種': '馬連', '馬番表示': '①-②'},
            {'券種': '単勝', '馬番表示': '①'},
        ],
    }
    apply_recovery_bet_policy(race)
    assert race['推奨券種'] == '見送り'
    assert [t['券種'] for t in race['推奨馬券一覧']] == ['単勝']
