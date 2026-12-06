import pytest

from arena.talk import TalkBuilder, HISTORY, MAX_WORD


def spell(b, text):
    for ch in text:
        b.sign(ch)


def test_letters_build_the_current_word():
    b = TalkBuilder()
    spell(b, 'HI')
    s = b.state()
    assert s['word'] == 'HI' and s['sentence'] == '' and s['speak_now'] is None and s['last'] == 'letter:I'


def test_space_inside_word_and_no_double_or_leading_spaces():
    b = TalkBuilder()
    b.sign('Space')
    assert b.word == ''
    spell(b, 'NO')
    b.sign('Space'); b.sign('Space')
    spell(b, 'WAY')
    assert b.word == 'NO WAY'


def test_confirm_commits_word_and_ignores_empty():
    b = TalkBuilder()
    b.sign('Confirm')
    assert b.sentence == ''
    spell(b, 'HI'); b.sign('Confirm')
    spell(b, 'YOU'); b.sign('Space'); b.sign('Confirm')
    assert b.sentence == 'HI YOU' and b.word == ''


def test_speak_marks_ready_clears_and_keeps_history():
    b = TalkBuilder()
    spell(b, 'HI'); b.sign('Confirm'); spell(b, 'BOB')       # unfinished word is included
    s = b.sign('Speak')
    assert s['speak_now'] == 'HI BOB' and s['sentence'] == '' and s['word'] == '' and s['history'] == ['HI BOB']
    assert b.letter('A')['speak_now'] is None                 # only announced once
    assert b.action('clear')['history'] == ['HI BOB']
    assert b.sign('Speak')['speak_now'] is None                # nothing to say


def test_history_keeps_last_five():
    b = TalkBuilder()
    for i in range(7):
        spell(b, 'ABCDEFG'[i]); b.sign('Speak')
    assert b.state()['history'] == list('CDEFG') and HISTORY == 5


def test_backspace_and_clear():
    b = TalkBuilder()
    spell(b, 'CAT'); b.sign('Confirm'); spell(b, 'DO')
    b.action('backspace')
    assert b.word == 'D'
    b.action('backspace'); b.action('backspace')                # empty word -> reopen last word
    assert b.word == 'CAT' and b.sentence == ''
    b.action('backspace')
    assert b.word == 'CA'
    b.action('confirm'); spell(b, 'X')
    s = b.action('clear')
    assert s['word'] == '' and s['sentence'] == ''
    assert TalkBuilder().action('backspace')['word'] == ''


def test_buttons_and_invalid_input():
    b = TalkBuilder()
    spell(b, 'OK')
    assert b.action('speak')['speak_now'] == 'OK'
    with pytest.raises(ValueError):
        b.action('explode')
    with pytest.raises(ValueError):
        b.sign('AB')


def test_word_length_is_capped():
    b = TalkBuilder()
    spell(b, 'A' * (MAX_WORD + 10))
    assert len(b.word) == MAX_WORD
