import unittest

from physics import DT, JETS, Match, Rotation, Ship, V, fraction_of_hit, multiply


class FlightTests(unittest.TestCase):
    def assert_vector_close(self, first, second, tolerance=1e-8):
        self.assertLess(first.distance_to(second), tolerance)

    def test_rotations_transform_both_directions(self):
        rotation = Rotation.from_vector(V(.53, -1.4, .74))
        vector = V(3, -5, 2)
        self.assert_vector_close(rotation.local(rotation.world(vector)), vector)

    def test_flight_pairs_produce_pitch_yaw_and_roll(self):
        for jet_keys, component, signed in (('58', 2, 1), ('9=', 1, -1), ('IO', 0, 1)):
            with self.subTest(jets=jet_keys):
                ship = Ship((0, 0, 0), Rotation(), 0)
                ship.active = {i for i, jet in enumerate(JETS) if jet.key in jet_keys}
                ship.step()
                self.assertGreater(signed * ship.omega[component], 0)
                self.assert_vector_close(ship.velocity, V())

    def test_cutoff_preserves_linear_and_angular_momentum(self):
        ship = Ship((0, 0, 0), Rotation(), 0)
        ship.velocity = V(5, -4, 3)
        ship.set_omega(V(.61, .81, 1.14))
        velocity, momentum, position = V(ship.velocity), V(ship.momentum), V(ship.position)
        energy = ship.omega.dot(momentum) * .5
        for _ in range(2400):
            ship.step()
        self.assert_vector_close(ship.position, position + velocity * (DT * 2400))
        self.assert_vector_close(ship.momentum, momentum)
        self.assertLess(abs(ship.omega.dot(momentum) * .5 - energy) / energy, .002)

    def test_breakup_preserves_mass_momenta_and_core_position(self):
        ship = Ship((31, -12, 9), Rotation.from_vector(V(-.9, .73, 2.31)), 0)
        ship.velocity = V(1.3, -2.4, .31)
        ship.set_omega(V(.72, -1.17, .59))
        ship.active = {0, 1, 2, 3, 12, 13}
        center, hull_point = V(ship.position), ship.world((0, 0, 0))
        mass, linear, angular = ship.mass, ship.mass * ship.velocity, V(ship.momentum)
        fragment, = ship.detach('port')
        self.assertEqual(ship.mass + fragment.mass, mass)
        self.assert_vector_close(ship.world((0, 0, 0)), hull_point)
        self.assert_vector_close(ship.velocity * ship.mass + fragment.velocity * fragment.mass, linear)
        self.assert_vector_close(sum((body.momentum + (body.position - center).cross(body.mass * body.velocity)
                                      for body in (ship, fragment)), V()), angular)
        self.assertEqual(ship.active, {1, 3})
        ship.toggle(0)
        self.assertEqual(ship.active, {1, 3})
        self.assert_vector_close(multiply(ship.inverse_tensor, multiply(ship.tensor, V(2, 3, 5))), V(2, 3, 5))

    def test_swept_hit_finds_sphere_between_endpoints(self):
        self.assertAlmostEqual(fraction_of_hit(V(-5, 0, 0), V(5, 0, 0), 1), .4)
        self.assertIsNone(fraction_of_hit(V(-5, 0, 1.1), V(5, 0, 1.1), 1))

    def test_free_fire_reaches_the_booster(self):
        match = Match(practice=True)
        for _ in range(144):
            match.step(fire=True)
        self.assertTrue(match.enemy.alive)
        self.assertNotIn('stbd', match.enemy.armor)
        self.assertTrue(any(part.key == 'stbd' and part.side == 1 for part in match.fragments))

    def test_idle_player_loses_the_duel(self):
        match = Match()
        for _ in range(2400):
            match.step()
            if match.finished is not None:
                break
        self.assertIsNotNone(match.finished)
        self.assertFalse(match.player.alive)
        self.assertTrue(match.enemy.alive)
        self.assertGreater(match.finished, 8)


if __name__ == '__main__':
    unittest.main()
