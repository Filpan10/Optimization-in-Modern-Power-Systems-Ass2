from src.data_loader import load_community
from src.contract_model import ContractModel

com = load_community("base")
print("R cost (expect 398.24):", round(ContractModel(com, "R").solve()["cost"], 2))
print("I cost (expect 480.67):", round(ContractModel(com, "I").solve()["cost"], 2))
