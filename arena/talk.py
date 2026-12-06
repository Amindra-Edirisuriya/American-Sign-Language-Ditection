"""Fingerspelling sentence builder for Talk mode (pure Python, no camera, no TTS).

Signs and buttons:
  letter      append to the current word
  Space       add a space inside the current word (ignored at the start or after a space)
  Confirm     commit the current word to the sentence
  Speak       commit any unfinished word, mark the sentence ready to speak (speak_now),
              store it in the history (last 5) and clear it
  backspace   delete the last letter; on an empty word, reopen the last sentence word
  clear       empty the current word and sentence (history stays)

The browser speaks `speak_now` with the Web Speech API; the server never produces audio.
"""
from collections import deque

MAX_WORD = 40
MAX_SENTENCE = 300
HISTORY = 5


class TalkBuilder:
    def __init__(self):
        self.word = ''
        self.words = []
        self.history = deque(maxlen=HISTORY)
        self.speak_now = None
        self.last = None

    @property
    def sentence(self):
        return ' '.join(self.words)

    def sign(self, label):
        """Apply a confirmed sign from the recognizer."""
        if label == 'Space':
            return self.space()
        if label == 'Confirm':
            return self.confirm()
        if label == 'Speak':
            return self.speak()
        if len(label) != 1 or not label.isalpha():
            raise ValueError(f'not a letter or control sign: {label!r}')
        return self.letter(label)

    def action(self, name):
        """Apply an on-screen button."""
        actions = {'backspace': self.backspace, 'clear': self.clear, 'speak': self.speak,
                   'space': self.space, 'confirm': self.confirm}
        if name not in actions:
            raise ValueError(f'unknown talk action {name!r}')
        return actions[name]()

    def _done(self, last):
        self.last = last
        return self.state()

    def letter(self, ch):
        self.speak_now = None
        if len(self.word) < MAX_WORD:
            self.word += ch.upper()
        return self._done(f'letter:{ch.upper()}')

    def space(self):
        self.speak_now = None
        if self.word and not self.word.endswith(' ') and len(self.word) < MAX_WORD:
            self.word += ' '
        return self._done('space')

    def confirm(self):
        self.speak_now = None
        word = ' '.join(self.word.split())
        if word and len(self.sentence) + len(word) + 1 <= MAX_SENTENCE:
            self.words.append(word)
            self.word = ''
        return self._done('confirm')

    def speak(self):
        self.confirm()
        text = self.sentence
        self.speak_now = text or None
        if text:
            self.history.append(text)
            self.words = []
        self.last = 'speak'
        return self.state()

    def backspace(self):
        self.speak_now = None
        if self.word:
            self.word = self.word[:-1]
        elif self.words:
            self.word = self.words.pop()
        return self._done('backspace')

    def clear(self):
        self.speak_now = None
        self.word, self.words = '', []
        return self._done('clear')

    def restore(self, saved):
        """Restore a state the page kept across a reconnect; invalid parts are ignored."""
        if not isinstance(saved, dict):
            return
        ok = lambda t, n: isinstance(t, str) and len(t) <= n and all(c == ' ' or ('A' <= c <= 'Z') for c in t)
        if ok(saved.get('word'), MAX_WORD):
            self.word = saved['word']
        if ok(saved.get('sentence'), MAX_SENTENCE):
            self.words = saved['sentence'].split()
        hist = saved.get('history')
        if isinstance(hist, list):
            self.history.clear()
            self.history.extend([h for h in hist[:50] if ok(h, MAX_SENTENCE) and h.strip()][-HISTORY:])

    def state(self):
        return {'type': 'talk_state', 'word': self.word, 'sentence': self.sentence,
                'history': list(self.history), 'speak_now': self.speak_now, 'last': self.last}
