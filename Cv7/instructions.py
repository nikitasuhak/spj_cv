# Spoločný jazykový model pre oba spôsoby odpovedania.
LLM_MODEL = "qwen2.5:3b"

# Pravidlá odpovede s vyhľadaným kontextom.
SYSTEM_PROMPT = (
    "Odpovedaj stručne po slovensky a výlučne podľa poskytnutých úryvkov. "
    "Na konci odpovede uveď ID úryvku, ktorý ju dokladá, v hranatých zátvorkách. "
    "Ak úryvky neobsahujú odpoveď, povedz: "
    "V poskytnutom kontexte nie je dostatok informácií."
)

# Pravidlo pre odpoveď bez kontextu.
NO_CONTEXT_PROMPT = "Odpovedaj stručne po slovensky."
