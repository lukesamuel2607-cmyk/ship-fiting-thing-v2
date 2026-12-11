"""Keyboard controls and fixed-step game loop for Vector Fault v2."""

from array import array
from math import exp, pi, sin
from random import Random

import pygame as pg

from physics import DT, JETS, Match
from view import Display, INK, SIZE


KEYS = {ord(thruster.key.lower()): i for i, thruster in enumerate(JETS)}
KEYS.update({getattr(pg, f'K_KP{number}'): KEYS[pg.K_0 + number] for number in range(10)})


class Game:
    def __init__(self):
        self.running = True
        self.overlay = 'intro'
        self.tactical = False
        self.match = Match(practice=True)
        self.accumulator = 0.0
        self.guide_return = None

    def reset(self, practice):
        self.match = Match(practice)
        self.overlay = None
        self.tactical = False
        self.accumulator = 0.0

    def handle(self, event):
        if event.type == pg.QUIT:
            self.running = False
        elif event.type == pg.WINDOWFOCUSLOST and self.overlay is None and self.match.finished is None:
            self.overlay = 'pause'
        elif event.type == pg.KEYDOWN:
            key = event.key
            if key in (pg.K_F1, pg.K_F2, pg.K_d, pg.K_b):
                self.reset(key in (pg.K_F2, pg.K_b))
            elif key == pg.K_RETURN and self.overlay == 'intro':
                self.reset(True)
            elif key == pg.K_r and self.overlay != 'intro':
                self.reset(self.match.practice)
            elif key == pg.K_x:
                self.match.player.active.clear()
            elif key == pg.K_c and self.overlay != 'intro':
                self.tactical = not self.tactical
            elif self.overlay == 'help' and key in (pg.K_h, pg.K_RETURN, pg.K_ESCAPE):
                self.overlay = self.guide_return
            elif key == pg.K_h and self.overlay != 'intro':
                self.guide_return = self.overlay
                self.overlay = 'help'
            elif key == pg.K_ESCAPE:
                if self.overlay == 'intro':
                    self.running = False
                elif self.match.finished is None:
                    self.overlay = None if self.overlay == 'pause' else 'pause'
            elif key == pg.K_RETURN and self.overlay == 'pause':
                self.overlay = None
            elif key in KEYS and self.overlay is None and self.match.finished is None:
                self.match.player.toggle(KEYS[key])

    def advance(self, frame_seconds, fire):
        if self.overlay is not None:
            return
        self.accumulator += min(frame_seconds, .10)
        while self.accumulator >= DT:
            self.match.step(fire)
            self.accumulator -= DT


def synthesize(duration, frequency, slide, noise, volume):
    rng = Random(524)
    rate = 22050
    samples = array('h')
    for index in range(round(duration * rate)):
        t = index / rate
        wave = sin(2 * pi * (frequency * t + slide * t * t / 2))
        signal = (1 - noise) * wave + noise * rng.uniform(-1, 1)
        envelope = min(1, t / .003) * exp(-5.4 * t / duration)
        samples.append(round(32767 * volume * envelope * signal))
    return pg.mixer.Sound(buffer=samples)


def sound_effects():
    if pg.mixer.get_init() != (22050, -16, 1):
        return {}
    return {
        'fire': synthesize(.15, 595, -2900, .25, .23),
        'hit': synthesize(.12, 131, -365, .67, .20),
        'break': synthesize(.35, 100, -190, .49, .37),
    }


def main():
    pg.mixer.pre_init(22050, -16, 1, 512)
    pg.init()
    window = pg.display.set_mode(SIZE, pg.RESIZABLE)
    pg.display.set_caption('Vector Fault v2')
    clock = pg.time.Clock()
    display = Display()
    game = Game()
    sounds = sound_effects()
    while game.running:
        dt = clock.tick(60) / 1000
        for event in pg.event.get():
            game.handle(event)
        elapsed = game.match.elapsed
        shots = game.match.shots_fired[0]
        game.advance(dt, pg.key.get_pressed()[pg.K_SPACE])
        if sounds:
            if game.match.shots_fired[0] != shots:
                sounds['fire'].play()
            fresh = [broke for _, time, broke in game.match.effects if time > elapsed]
            if fresh:
                sounds['break' if any(fresh) else 'hit'].play()
        image = display.frame(game)
        width, height = window.get_size()
        scale = min(width / SIZE[0], height / SIZE[1])
        fitted = max(1, round(scale * SIZE[0])), max(1, round(scale * SIZE[1]))
        if fitted != SIZE:
            image = pg.transform.smoothscale(image, fitted)
        window.fill(INK)
        window.blit(image, ((width - fitted[0]) // 2, (height - fitted[1]) // 2))
        pg.display.flip()
    pg.quit()


if __name__ == '__main__':
    main()
