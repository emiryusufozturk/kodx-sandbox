from solution import *
def test_temel():
    assert roma_rakami(1) == "I"
    assert roma_rakami(3) == "III"
def test_cikarma():
    assert roma_rakami(4) == "IV"
    assert roma_rakami(9) == "IX"
    assert roma_rakami(40) == "XL"
    assert roma_rakami(90) == "XC"
    assert roma_rakami(400) == "CD"
    assert roma_rakami(900) == "CM"
def test_karisik():
    assert roma_rakami(14) == "XIV"
    assert roma_rakami(1994) == "MCMXCIV"
    assert roma_rakami(2024) == "MMXXIV"
def test_sinir():
    assert roma_rakami(3999) == "MMMCMXCIX"
