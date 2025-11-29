import pandas as pd
import matplotlib.pyplot as plt
from logic import AlgorytmGenetyczny  

PLIK_DANYCH = 'genetic_algorithm/data.csv'
UDZWIG_PLECAKA = 6404180

def wczytaj_dane(sciezka):
    """Wczytuje dane i czyści formatowanie liczb (usuwa spacje)"""
    try:
        df = pd.read_csv(sciezka, sep='\t')
        
        def clean_number(x):
            if isinstance(x, str):
                return int(x.replace(' ', '').replace('\xa0', ''))
            return int(x)

 
        col_waga = [c for c in df.columns if 'Waga' in c][0]
        col_wartosc = [c for c in df.columns if 'Wartość' in c][0]
        col_nazwa = [c for c in df.columns if 'Nazwa' in c][0]

        df['clean_weight'] = df[col_waga].apply(clean_number)
        df['clean_value'] = df[col_wartosc].apply(clean_number)
        
        items = df[['clean_weight', 'clean_value', col_nazwa]].values.tolist()
        return items
        
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {sciezka}")
        return []
    except Exception as e:
        print(f"Błąd podczas wczytywania danych: {e}")
        return []

def main():
    przedmioty = wczytaj_dane(PLIK_DANYCH)
    if not przedmioty:
        return

    print(f"Wczytano {len(przedmioty)} przedmiotów")
    print(f"Udźwig plecaka: {UDZWIG_PLECAKA}")

    eksperymenty = [
        {'nazwa': 'Ruletka + 1-punktowe', 'sel': 'ruletka', 'cx': 'jednopunktowe'},
        {'nazwa': 'Ruletka + 2-punktowe', 'sel': 'ruletka', 'cx': 'dwupunktowe'},
        {'nazwa': 'Turniej + 1-punktowe', 'sel': 'turniej', 'cx': 'jednopunktowe'},
        {'nazwa': 'Turniej + 2-punktowe', 'sel': 'turniej', 'cx': 'dwupunktowe'},
    ]

    N_POPULACJI = 100
    L_ITERACJI = 100
    P_KRZYZOWANIA = 0.8
    P_MUTACJI = 0.05

    wyniki = {}
    
    plt.figure(figsize=(10, 6))

    print("\nRozpoczyna eksperymenty...")
    for exp in eksperymenty:
        print(f" -> Uruchamia: {exp['nazwa']}")
        
        ga = AlgorytmGenetyczny(
            przedmioty=przedmioty,
            udzwig=UDZWIG_PLECAKA,
            n_populacji=N_POPULACJI,
            p_krzyzowania=P_KRZYZOWANIA,
            p_mutacji=P_MUTACJI,
            liczba_iteracji=L_ITERACJI,
            metoda_selekcji=exp['sel'],
            metoda_krzyzowania=exp['cx']
        )
        
        best_fit, historia, best_osobnik = ga.uruchom()
        
        szczegoly = ga.pobierz_szczegoly_rozwiazania(best_osobnik)
        wyniki[exp['nazwa']] = {
            'fitness': best_fit,
            'historia': historia,
            'waga_koncowa': szczegoly[0],
            'przedmioty': szczegoly[2]
        }
        
        plt.plot(historia, label=exp['nazwa'])

    plt.title(f'Porównanie metod (N={N_POPULACJI}, T={L_ITERACJI}, Pm={P_MUTACJI})')
    plt.xlabel('Iteracja')
    plt.ylabel('Wartość plecaka (Fitness)')
    plt.legend()
    plt.grid(True)
    plt.savefig('genetic_algorithm/wyniki_eksperymentow.png')
    print("\nWykres zapisano jako 'wyniki_eksperymentow.png'.")
    plt.show()

    print("\n--- PODSUMOWANIE WYNIKÓW ---")
    najlepszy_exp_nazwa = max(wyniki, key=lambda x: wyniki[x]['fitness'])
    
    for nazwa, dane in wyniki.items():
        print(f"\nEksperyment: {nazwa}")
        print(f"  Maksymalna wartość: {dane['fitness']}")
        print(f"  Wykorzystana waga:  {dane['waga_koncowa']} / {UDZWIG_PLECAKA}")
        print(f"  Liczba przedmiotów: {len(dane['przedmioty'])}")

    print(f"\nNAJLEPSZA KONFIGURACJA: {najlepszy_exp_nazwa}")
    print("Zabrane przedmioty w najlepszym rozwiązaniu:")
    for p in wyniki[najlepszy_exp_nazwa]['przedmioty']:
        print(f" - {p}")

if __name__ == "__main__":
    main()