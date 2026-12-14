import math
import unittest
from dataclasses import replace
from unittest.mock import patch
from anchor_sa import anchor_repair_simulated_annealing as solve
from test_metaheuristics import MetaheuristicTests

class IndividualTemperatureTests(unittest.TestCase):
    def test_equal_temperatures_preserve_trajectory(self):
        data=MetaheuristicTests.two_item_instance()
        opts=dict(iterations=80,population_size=4,seed=9,cotrans_probability=.3,cooling_rate=1,capture_population=True)
        plain=solve(data,temperature_control=lambda:17,**opts)
        controlled=solve(data,individual_temperature_control=lambda values:[17]*len(values),**opts)
        self.assertEqual(plain,controlled)

    def test_recipient_temperature_for_both_move_types(self):
        data=MetaheuristicTests.two_item_instance()
        base=solve(data,iterations=0,population_size=2,seed=1)
        class Decoder:
            def __init__(self,instance):pass
            def decode(self,state):return replace(base,objective=state,revenue=state)
        exponents=[]
        real_exp=math.exp
        with patch('anchor_sa.AnchorDecoder',Decoder), patch('anchor_sa._random_state',side_effect=[10,20]), patch('anchor_sa._neighbor',side_effect=lambda state,*a:state-1), patch('anchor_sa._cooperate',side_effect=lambda state,*a:state-1), patch('anchor_sa.math.exp',side_effect=lambda x:exponents.append(x) or real_exp(x)):
            solve(data,iterations=1,population_size=2,seed=1,cotrans_probability=1,individual_temperature_control=lambda values:[2,4])
        self.assertEqual(exponents,[-.5,-.25,-.5,-.25])

    def test_invalid_vectors(self):
        for values in ([1],[-1,2],[float('nan'),2]):
            with self.assertRaises(ValueError):
                solve(MetaheuristicTests.two_item_instance(),iterations=1,population_size=2,individual_temperature_control=lambda _:values)

if __name__=='__main__':unittest.main()
