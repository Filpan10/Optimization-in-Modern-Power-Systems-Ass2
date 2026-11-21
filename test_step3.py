from src.data_loader import load_community
from src.contract_model import ContractModel

C = ContractModel(load_community("base"), "C").solve()
print("C cost (expect 372.16):", round(C["cost"], 2))
print("Budget = sum mu*cap (expect 163.77):", round((C["mu"] * 9.39).sum(), 2))
