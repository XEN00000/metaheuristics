import random
import copy

class AlgorytmGenetyczny:
    def __init__(self, przedmioty, udzwig, n_populacji, p_krzyzowania, p_mutacji, liczba_iteracji, 
                 metoda_selekcji, metoda_krzyzowania):
        """
        Inicjalizacja algorytmu.
        
        :param przedmioty: Lista list/krotek [waga, wartość, nazwa]
        :param udzwig: Maksymalna waga plecaka
        :param n_populacji: Liczba osobników w populacji
        :param p_krzyzowania: Prawdopodobieństwo krzyżowania (0.0 - 1.0)
        :param p_mutacji: Prawdopodobieństwo mutacji (0.0 - 1.0)
        :param liczba_iteracji: Liczba pokoleń
        :param metoda_selekcji: 'ruletka' lub 'turniej'
        :param metoda_krzyzowania: 'jednopunktowe' lub 'dwupunktowe'
        """
        self.przedmioty = przedmioty
        self.udzwig = udzwig
        self.n = n_populacji
        self.pc = p_krzyzowania
        self.pm = p_mutacji
        self.t = liczba_iteracji
        self.sel_method = metoda_selekcji
        self.cx_method = metoda_krzyzowania
        
        self.liczba_genow = len(przedmioty)
        self.populacja = []
        self.best_history = []

    def fitness(self, osobnik):
        """Oblicza przystosowanie. Jeśli waga przekroczona, zwraca 0."""
        waga = 0
        wartosc = 0
        for i in range(self.liczba_genow):
            if osobnik[i] == 1:
                waga += self.przedmioty[i][0]
                wartosc += self.przedmioty[i][1]
        
        if waga > self.udzwig:
            return 0
        return wartosc

    def inicjalizacja(self):
        self.populacja = []
        for _ in range(self.n):
            osobnik = [random.randint(0, 1) for _ in range(self.liczba_genow)]
            self.populacja.append(osobnik)

    def selekcja_ruletka(self):
        wartosci_fitness = [self.fitness(os) for os in self.populacja]
        suma = sum(wartosci_fitness)
        if suma == 0: 
            return random.choices(self.populacja, k=2)
        
        probs = [f / suma for f in wartosci_fitness]
        return random.choices(self.populacja, weights=probs, k=2)

    def selekcja_turniejowa(self, k=3):
        def jeden_turniej():
            uczestnicy = random.sample(self.populacja, k)
            return max(uczestnicy, key=self.fitness)
        return jeden_turniej(), jeden_turniej()

    def krzyzowanie(self, r1, r2):
        if random.random() >= self.pc:
            return r1, r2
        
        if self.cx_method == 'jednopunktowe':
            pkt = random.randint(1, self.liczba_genow - 1)
            d1 = r1[:pkt] + r2[pkt:]
            d2 = r2[:pkt] + r1[pkt:]
            return d1, d2
        
        elif self.cx_method == 'dwupunktowe':
            p1 = random.randint(1, self.liczba_genow - 2)
            p2 = random.randint(p1 + 1, self.liczba_genow - 1)
            d1 = r1[:p1] + r2[p1:p2] + r1[p2:]
            d2 = r2[:p1] + r1[p1:p2] + r2[p2:]
            return d1, d2
            
        return r1, r2

    def mutacja(self, osobnik):
        zmutowany = list(osobnik)
        for i in range(self.liczba_genow):
            if random.random() < self.pm:
                zmutowany[i] = 1 - zmutowany[i]
        return zmutowany

    def pobierz_szczegoly_rozwiazania(self, osobnik):
        """Pomocnicza metoda do wyciągania czytelnych danych o wyniku."""
        waga = 0
        wartosc = 0
        wybrane_nazwy = []
        for i in range(self.liczba_genow):
            if osobnik[i] == 1:
                waga += self.przedmioty[i][0]
                wartosc += self.przedmioty[i][1]
                wybrane_nazwy.append(self.przedmioty[i][2])
        return waga, wartosc, wybrane_nazwy

    def uruchom(self):
        self.inicjalizacja()
        self.best_history = []
        
        globalnie_najlepszy_osobnik = None
        globalnie_najlepszy_fitness = 0

        for _ in range(self.t):
            obecny_najlepszy = max(self.populacja, key=self.fitness)
            fitness_najlepszego = self.fitness(obecny_najlepszy)
            
            if fitness_najlepszego > globalnie_najlepszy_fitness:
                globalnie_najlepszy_fitness = fitness_najlepszego
                globalnie_najlepszy_osobnik = list(obecny_najlepszy)
            
            self.best_history.append(fitness_najlepszego)
            
            nowa_populacja = [obecny_najlepszy]

            while len(nowa_populacja) < self.n:
                if self.sel_method == 'ruletka':
                    r1, r2 = self.selekcja_ruletka()
                else:
                    r1, r2 = self.selekcja_turniejowa()
                
                d1, d2 = self.krzyzowanie(r1, r2)
                
                d1 = self.mutacja(d1)
                d2 = self.mutacja(d2)
                
                nowa_populacja.append(d1)
                if len(nowa_populacja) < self.n:
                    nowa_populacja.append(d2)
            
            self.populacja = nowa_populacja

        return globalnie_najlepszy_fitness, self.best_history, globalnie_najlepszy_osobnik