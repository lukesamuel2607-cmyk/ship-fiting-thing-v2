"""Software 3D renderer and flight instruments."""

from dataclasses import dataclass
from math import cos, degrees, pi, sin
from random import Random

import pygame as pg
from pygame import Vector2

from physics import AXES, JETS, MODULES, MUZZLE, V


SIZE = (1280, 800)
FIELD = pg.Rect(29, 82, 920, 618)
PANEL = pg.Rect(967, 82, 284, 618)
INK = (8, 13, 22)
SPACE = (8, 17, 28)
SLATE = (15, 26, 41)
EDGE = (46, 68, 89)
TEXT = (230, 239, 248)
MUTED = (151, 176, 201)
CYAN = (95, 235, 210)
RED = (255, 128, 124)
EMBER = (255, 185, 101)
COLORS = (CYAN, RED)
LIGHT = V(-.4, -.65, .89).normalize()


def tint(a, b, amount):
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


def pixel(point):
    return round(point[0]), round(point[1])


def hull(sections, sides=8):
    rings = [tuple(V(x, y * cos((i + .5) * 2 * pi / sides), z * sin((i + .5) * 2 * pi / sides) + lift)
                   for i in range(sides)) for x, y, z, lift in sections]
    polygons = [tuple(reversed(rings[0]))]
    for aft, forward in zip(rings, rings[1:]):
        for i in range(sides):
            j = (i + 1) % sides
            polygons.append((aft[i], aft[j], forward[j], forward[i]))
    polygons.append(rings[-1])
    return [((face[1] - face[0]).cross(face[2] - face[0]).normalize(), face) for face in polygons]


MESHES = {
    'core': hull(((-1.03, .58, .44, 0), (-.63, .99, .64, 0), (.52, .89, .58, .02), (1.05, .49, .38, 0))),
    'port': hull(((-.85, .31, .36, 0), (-.56, .58, .55, 0), (.46, .52, .54, 0), (.89, .31, .33, 0))),
    'nose': hull(((-.80, .62, .43, 0), (-.38, .65, .45, 0), (.41, .40, .32, 0), (.89, .17, .16, 0))),
    'tail': hull(((-.65, .52, .39, 0), (-.19, .66, .52, 0), (.64, .37, .33, 0))),
    'cockpit': hull(((-.44, .37, .12, .54), (-.14, .39, .17, .58), (.38, .28, .13, .56), (.72, .13, .06, .46)), 6),
    'brace': hull(((-.36, 1.53, .14, 0), (.02, 1.61, .16, 0), (.24, 1.43, .11, 0)), 4),
}
MESHES['stbd'] = MESHES['port']
NEAR = .28


@dataclass
class Camera:
    eye: V
    forward: V
    right: V
    up: V
    focal: float

    @classmethod
    def look(cls, eye, direction, up, focal):
        forward = direction.normalize()
        right = up.cross(forward).normalize()
        return cls(eye, forward, right, forward.cross(right), focal)

    def coordinates(self, offset):
        return V(offset.dot(self.right), offset.dot(self.up), offset.dot(self.forward))

    def project_relative(self, local):
        return Vector2(FIELD.centerx + self.focal * local.x / local.z,
                       FIELD.centery - self.focal * local.y / local.z)

    def locate(self, world):
        local = self.coordinates(world - self.eye)
        return self.project_relative(local) if local.z > NEAR else None

    def line(self, first, second):
        a, b = (self.coordinates(point - self.eye) for point in (first, second))
        if a.z < NEAR and b.z < NEAR:
            return None
        if a.z < NEAR:
            a = a.lerp(b, (NEAR - a.z) / (b.z - a.z))
        elif b.z < NEAR:
            b = b.lerp(a, (NEAR - b.z) / (a.z - b.z))
        return self.project_relative(a), self.project_relative(b)

    def polygon(self, vertices):
        local = [self.coordinates(vertex - self.eye) for vertex in vertices]
        clipped = []
        for a, b in zip(local[-1:] + local[:-1], local):
            if (a.z < NEAR) != (b.z < NEAR):
                clipped.append(a.lerp(b, (NEAR - a.z) / (b.z - a.z)))
            if b.z >= NEAR:
                clipped.append(b)
        if len(clipped) < 3:
            return None
        depth = sum(point.z for point in local) / len(local)
        return depth, [self.project_relative(point) for point in clipped]


class Display:
    def __init__(self):
        self.surface = pg.Surface(SIZE)
        self.title = pg.font.SysFont('Bahnschrift,DejaVu Sans', 35, bold=True)
        self.heading = pg.font.SysFont('Bahnschrift,DejaVu Sans', 46, bold=True)
        self.body = pg.font.SysFont('Segoe UI,DejaVu Sans', 19)
        self.mono = pg.font.SysFont('Cascadia Mono,Consolas,DejaVu Sans Mono', 16)
        self.small = pg.font.SysFont('Cascadia Mono,Consolas,DejaVu Sans Mono', 13)
        rng = Random(219)
        self.stars = []
        for _ in range(2700):
            y = rng.uniform(-1, 1)
            azimuth = rng.uniform(0, 2 * pi)
            r = (1 - y * y) ** .5
            self.stars.append((V(r * cos(azimuth), r * sin(azimuth), y), rng.random()))

    def text(self, value, point, color=TEXT, font=None, anchor='topleft'):
        image = (font or self.small).render(value, True, color)
        self.surface.blit(image, image.get_rect(**{anchor: pixel(point)}))

    def box(self, rect, fill=SLATE, border=EDGE, radius=8):
        pg.draw.rect(self.surface, fill, rect, border_radius=radius)
        pg.draw.rect(self.surface, border, rect, 1, border_radius=radius)

    def camera(self, game):
        first, second = game.match.positions()
        ship = game.match.player
        if game.tactical or game.match.finished is not None:
            middle = (first + second) / 2
            direction = V(.38, .66, -.64).normalize()
            distance = max(16, (second - first).length() * 1.05 + 12)
            return Camera.look(middle - direction * distance, direction, AXES[2], 590)
        forward = ship.orientation.world(AXES[0])
        up = ship.orientation.world(AXES[2])
        eye = ship.position - 10.6 * forward + 3.9 * up
        return Camera.look(eye, 28 * forward - 3.9 * up, up, 650)

    def world_line(self, camera, a, b, color, width=1):
        line = camera.line(a, b)
        if line:
            pg.draw.line(self.surface, color, *line, width)

    def background(self, camera, game):
        self.surface.fill(SPACE, FIELD)
        for direction, shade in self.stars:
            if direction.dot(camera.forward) > .63:
                point = camera.project_relative(camera.coordinates(direction))
                if FIELD.collidepoint(point):
                    color = tint((22, 40, 60), (136, 169, 199), shade ** 4)
                    pg.draw.circle(self.surface, color, pixel(point), 2 if shade > .99 else 1)
        if game.tactical:
            first, second = game.match.positions()
            middle = (first + second) / 2
            extent = max(25, first.distance_to(second) * .75)
            spacing = max(5, round(extent / 8))
            base = V(round(middle.x / spacing) * spacing, round(middle.y / spacing) * spacing,
                     min(first.z, second.z) - 5)
            for i in range(-8, 9):
                self.world_line(camera, base + V(-8, i, 0) * spacing,
                                base + V(8, i, 0) * spacing, (26, 45, 61))
                self.world_line(camera, base + V(i, -8, 0) * spacing,
                                base + V(i, 8, 0) * spacing, (26, 45, 61))
            for point in (first, second):
                self.world_line(camera, point, V(point.x, point.y, base.z), EDGE)

    def mesh(self, scene, camera, key, center, orientation, accent, health=1.0, debris=False):
        for normal, vertices in MESHES[key]:
            normal = orientation.world(normal)
            first = center + orientation.world(vertices[0])
            if normal.dot(camera.eye - first) <= 0:
                continue
            face = camera.polygon([first] + [center + orientation.world(vertex) for vertex in vertices[1:]])
            if face is None:
                continue
            depth, polygon = face
            shade = max(0, normal.dot(LIGHT))
            edge = tint((106, 91, 97), accent, .35 + .65 * health)
            body = tint((18, 30, 46), edge, .16 + .35 * shade)
            if key == 'cockpit':
                body = tint((9, 27, 38), CYAN, .21 + .30 * shade)
            stroke = tint(body, edge, (.26 if debris else .38) + .33 * shade)
            scene.append((depth, polygon, body, stroke))

    def models(self, camera, match):
        scene = []
        for ship in match.ships:
            if not ship.alive:
                continue
            color = COLORS[ship.side]
            for key, hp in ship.armor.items():
                module = MODULES[key]
                self.mesh(scene, camera, key, ship.world(module.center), ship.orientation, color, hp / module.hp)
            self.mesh(scene, camera, 'cockpit', ship.world((0, 0, 0)), ship.orientation, color)
            if 'port' in ship.armor and 'stbd' in ship.armor:
                self.mesh(scene, camera, 'brace', ship.world((-.4, 0, 0)), ship.orientation, color)
            else:
                for key in ('port', 'stbd'):
                    if key in ship.armor:
                        self.world_line(camera, ship.world((-.4, 0, 0)), ship.world(MODULES[key].center), EDGE, 3)
            for index in sorted(ship.active):
                jet = JETS[index]
                base = ship.world(jet.mount)
                direction = -ship.orientation.world(V(jet.force).normalize())
                side = direction.cross(camera.eye - base)
                if side.length_squared() > 1e-8:
                    side.scale_to_length(.18)
                length = .88 + .055 * ((index * 19 + int(match.elapsed * 120) * 37) % 13)
                face = camera.polygon((base + side, base + direction * length, base - side))
                if face:
                    depth, points = face
                    scene.append((depth, points, (242, 136, 62), EMBER))
        for part in match.fragments:
            self.mesh(scene, camera, part.key, part.position, part.orientation, COLORS[part.side], .27, debris=True)
        for _, polygon, color, edge in sorted(scene, key=lambda item: item[0], reverse=True):
            pg.draw.polygon(self.surface, color, polygon)
            pg.draw.polygon(self.surface, edge, polygon, 1)

    def effects(self, camera, match):
        for pulse in match.pulses:
            self.world_line(camera, pulse.position, pulse.position - pulse.velocity * .016, COLORS[pulse.side], 2)
            point = camera.locate(pulse.position)
            if point and FIELD.collidepoint(point):
                pg.draw.circle(self.surface, TEXT, pixel(point), 2)
        for point, born, broken in match.effects:
            age = match.elapsed - born
            duration = .68 if broken else .21
            depth = (point - camera.eye).dot(camera.forward)
            position = camera.locate(point)
            if position is None or age > duration or not FIELD.collidepoint(position):
                continue
            u = age / duration
            radius = max(2, min(70, round(camera.focal / depth * (.11 + u * (2.0 if broken else .56)))))
            color = tint(EMBER, SPACE, u ** .65)
            pg.draw.circle(self.surface, color, pixel(position), radius, 1)
            if broken:
                for i in range(8):
                    theta = i * 2 * pi / 8 + .22
                    mark = Vector2(cos(theta), sin(theta)) * radius
                    pg.draw.line(self.surface, color, position + mark * .69, position + mark)

    def target_marker(self, camera, match, tactical):
        player, enemy = match.ships
        if not enemy.alive:
            return
        name = 'TARGET' if match.practice else 'RIVAL'
        point = camera.locate(enemy.position)
        interior = FIELD.inflate(-82, -100)
        if point is not None and interior.collidepoint(point):
            size = min(40, max(14, camera.focal * 2.75 / (enemy.position - camera.eye).length()))
            for x in (-1, 1):
                for y in (-1, 1):
                    corner = point + Vector2(size * x, size * y)
                    pg.draw.lines(self.surface, tint(SPACE, RED, .65), False,
                                  (corner - Vector2(x * 7, 0), corner, corner - Vector2(0, y * 7)))
            self.text(name, point - Vector2(0, size + 5), RED, anchor='midbottom')
        elif not tactical:
            local = camera.coordinates(enemy.position - camera.eye)
            direction = Vector2(local.x, -local.y)
            if direction.length_squared() < 1e-6:
                direction = Vector2(0, 1)
            direction.normalize_ip()
            extent = min(interior.width / (2 * max(abs(direction.x), 1e-6)),
                         interior.height / (2 * max(abs(direction.y), 1e-6)))
            tip = Vector2(FIELD.center) + direction * extent
            back = tip - direction * 10
            pg.draw.polygon(self.surface, RED, (tip, back + direction.rotate(90) * 5, back - direction.rotate(90) * 5))
            self.text(f'{name} BEHIND' if local.z < 0 else name, tip - direction * 55, RED, anchor='center')
        if tactical and player.alive:
            point = camera.locate(player.position)
            if point is not None:
                self.text('YOU', point + Vector2(0, 21), CYAN, anchor='midtop')

    def reticle(self, camera, match, tactical):
        player, enemy = match.ships
        if not player.alive or 'nose' not in player.armor or tactical:
            return
        depth = max(12, player.position.distance_to(enemy.position))
        point = camera.locate(player.world(MUZZLE + V(depth, 0, 0)))
        if point is not None:
            color = tint(SPACE, CYAN, .72)
            pg.draw.circle(self.surface, color, pixel(point), 9, 1)
            for axis in (Vector2(1, 0), Vector2(0, 1), Vector2(-1, 0), Vector2(0, -1)):
                pg.draw.line(self.surface, color, point + axis * 12, point + axis * 17)

    def field(self, game):
        match = game.match
        camera = self.camera(game)
        self.surface.set_clip(FIELD)
        self.background(camera, game)
        self.models(camera, match)
        self.effects(camera, match)
        self.reticle(camera, match, game.tactical)
        self.target_marker(camera, match, game.tactical)
        mode = 'FREE FIRE' if match.practice else 'DUEL'
        camera_name = 'TACTICAL' if game.tactical or match.finished is not None else 'CHASE'
        self.text(f'{mode}  /  {camera_name}', (FIELD.left + 16, FIELD.top + 14), CYAN, self.mono)
        shown_time = match.finished if match.finished is not None else match.elapsed
        self.text(f'{shown_time:06.1f} s', (FIELD.right - 16, FIELD.top + 15), MUTED, anchor='topright')
        if not match.practice and match.elapsed < 3 and game.overlay is None:
            self.text('Rival engines on standby', (FIELD.left + 16, FIELD.top + 40), MUTED)
        for index, (time, side, key) in enumerate(match.events[-2:]):
            if match.elapsed - time < 6:
                who = 'YOU' if side == 0 else ('TARGET' if match.practice else 'RIVAL')
                event = 'Core lost' if key == 'core' else f'{MODULES[key].label} detached'
                self.text(f'{who}  /  {event}', (FIELD.left + 16, FIELD.bottom - 58 + index * 21), COLORS[side], self.mono)
        self.surface.set_clip(None)
        pg.draw.rect(self.surface, EDGE, FIELD, 1)

    def instruments(self, match):
        player = match.player
        x = PANEL.x + 14
        self.box(PANEL)
        self.text('FLIGHT TELEMETRY', (x, 99), CYAN, self.mono)
        speed = player.velocity.length()
        distance = match.positions()[0].distance_to(match.positions()[1])
        self.text('SPEED', (x, 127), MUTED)
        self.text('RANGE', (x + 131, 127), MUTED)
        self.text(f'{speed:.1f} m/s', (x, 146), TEXT, self.mono)
        self.text(f'{distance:.1f} m', (x + 131, 146), TEXT, self.mono)
        omega = player.orientation.local(player.omega)
        self.text('ROLL       PITCH      YAW', (x, 174), MUTED)
        for i, value in enumerate((omega.x, -omega.y, omega.z)):
            self.text(f'{degrees(value):+.0f} °/s', (x + i * 86, 190), TEXT)
        self.text(f'{player.mass:.0f} kg' if player.alive else 'Core lost', (x, 214), MUTED)
        gun = ('GUN LOST' if 'nose' not in player.armor else 'CYCLING' if player.cooldown > 0 else 'GUN READY')
        self.text(gun, (PANEL.right - 14, 214), CYAN if gun == 'GUN READY' else EMBER, anchor='topright')

        pg.draw.line(self.surface, EDGE, (x, 240), (PANEL.right - 14, 240))
        self.text('THRUSTERS', (x, 252), TEXT, self.mono)
        self.text('Tap to toggle', (PANEL.right - 14, 253), MUTED, anchor='topright')
        for i, jet in enumerate(JETS):
            live = i in player.active
            available = jet.part in player.armor
            row, col = divmod(i, 2)
            rect = pg.Rect(x + col * 130, 277 + row * 29, 124, 25)
            color = EMBER if live else MUTED if available else RED
            self.box(rect, (41, 31, 25) if live else (10, 19, 31), color if live else EDGE, 4)
            self.text(jet.key, (rect.left + 7, rect.centery), color, self.mono, 'midleft')
            self.text(jet.label if available else 'Lost', (rect.left + 25, rect.centery), color, anchor='midleft')

        pg.draw.line(self.surface, EDGE, (x, 518), (PANEL.right - 14, 518))
        self.text('ARMOR', (x, 529), TEXT, self.mono)
        self.text('YOU', (PANEL.right - 78, 530), CYAN, anchor='topright')
        self.text('TARGET' if match.practice else 'RIVAL', (PANEL.right - 14, 530), RED, anchor='topright')
        for i, (key, short) in enumerate(zip(MODULES, ('Core', 'Port booster', 'Stbd booster', 'Nose + gun', 'Tail'))):
            y = 555 + i * 24
            self.text(short, (x, y), MUTED if key in player.armor else RED)
            for j, ship in enumerate(match.ships):
                hp = ship.armor.get(key, 0)
                for k in range(MODULES[key].hp):
                    pg.draw.rect(self.surface, COLORS[j] if k < hp else (41, 57, 75),
                                 (PANEL.right - 119 + j * 63 + k * 5, y + 3, 4, 9))

    def footer(self):
        self.box(pg.Rect(29, 716, 1222, 60))
        self.text('PAIRED JETS', (45, 728), MUTED)
        self.text('1+2 Forward    3+4 Reverse    5+8 / 6+7 Yaw    9+= / 0+- Pitch    I+O / U+P Roll',
                  (159, 726), TEXT, self.mono)
        self.text('SPACE Fire     X Cut thrust    C Camera       R Restart          H Guide     Esc Pause',
                  (159, 751), MUTED)

    def modal(self, title, lines, action, hint):
        veil = pg.Surface(FIELD.size, pg.SRCALPHA)
        veil.fill((6, 13, 22, 171))
        self.surface.blit(veil, FIELD.topleft)
        rect = pg.Rect(FIELD.centerx - 326, FIELD.centery - 159, 652, 318)
        self.box(rect, (13, 23, 38), tint(EDGE, CYAN, .38), 12)
        x = rect.left + 31
        self.text(title, (x, rect.top + 30), TEXT, self.heading)
        for i, line in enumerate(lines):
            self.text(line, (x, rect.top + 111 + i * 29), MUTED, self.body)
        self.text(action, (x, rect.bottom - 72), CYAN, self.mono)
        self.text(hint, (x, rect.bottom - 43), MUTED)

    def frame(self, game):
        match = game.match
        self.surface.fill(INK)
        self.text('VECTOR FAULT', (29, 22), TEXT, self.title)
        self.text('V2', (313, 36), CYAN, self.mono)
        self.text('F1  Duel     F2  Free fire', (1251, 37), MUTED, self.mono, 'topright')
        self.field(game)
        self.instruments(match)
        self.footer()
        if game.overlay in ('intro', 'help'):
            self.modal('Manual flight', (
                'Tap a key to switch one thruster. The jets stay on until you cut them.',
                'Pulse the opposite pair to stop a turn. Hold Space to fire.',
                'Free fire puts a booster in your sights. C switches camera views.',
            ), 'F2  Free fire      F1  Duel', 'ENTER  Start free fire' if game.overlay == 'intro' else 'H or ENTER  Close guide')
        elif game.overlay == 'pause':
            self.modal('Paused', ('Thruster switches keep their current positions.',), 'ENTER or ESC  Resume', 'R  Restart')
        elif match.finished is not None:
            results = ('Both cores lost' if not any(ship.alive for ship in match.ships) else
                       'Core lost' if not match.player.alive else 'Target destroyed' if match.practice else 'Duel won')
            self.modal(results, (f'Flight time      {match.finished:.1f} s', f'Pulses fired    {match.shots_fired[0]}'),
                       'R  Fly again', 'F1  Duel     F2  Free fire')
        return self.surface
