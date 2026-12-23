from __future__ import annotations

from pathlib import Path

import neat

from ai.config_loader import load_neat_config, validate_neat_config
from ai.network_factory import NetworkFactory


class PopulationManager:
    def __init__(
        self,
        config: neat.Config | str | Path | None = None,
        *,
        seed: int | None = None,
        population: neat.Population | None = None,
    ):
        if config is None or isinstance(config, (str, Path)):
            config = load_neat_config(config)
        self.config = validate_neat_config(config)
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int)
        ):
            raise TypeError("seed must be an int or None")
        if population is not None and not isinstance(population, neat.Population):
            raise TypeError("population must be a neat.Population or None")
        self.requested_seed = seed
        self.seed = self.config.seed if seed is None else seed
        self.population = (
            neat.Population(self.config, seed=seed)
            if population is None
            else population
        )
        self.network_factory = NetworkFactory(self.config)

    @property
    def genomes(self) -> dict[int, neat.DefaultGenome]:
        return self.population.population

    @property
    def genome_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.genomes))

    @property
    def size(self) -> int:
        return len(self.genomes)

    @property
    def generation(self) -> int:
        return self.population.generation

    @property
    def species_count(self) -> int:
        return len(self.population.species.species)

    def get_genome(self, key: int) -> neat.DefaultGenome:
        return self.genomes[key]

    def create_network(self, genome: neat.DefaultGenome) -> neat.nn.FeedForwardNetwork:
        return self.network_factory.create_network(genome)

    def create_networks(self) -> dict[int, neat.nn.FeedForwardNetwork]:
        return {
            key: self.create_network(genome)
            for key, genome in self.genomes.items()
        }

    def info(self) -> dict[str, int | None]:
        return {
            "population_size": self.config.pop_size,
            "genome_count": self.size,
            "generation": self.generation,
            "species_count": self.species_count,
            "seed": self.seed,
        }
