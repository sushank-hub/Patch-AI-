import unittest
from subject import *

class Regression(unittest.TestCase):
    def test_duplicates(self): self.assertEqual(distinct([1,1,2]),[1,2])
    def test_order(self): self.assertEqual(distinct(['b','a','b','c']),['b','a','c'])
    def test_already_distinct(self): self.assertEqual(distinct([3,1]),[3,1])
    def test_empty(self): self.assertEqual(distinct([]),[])
