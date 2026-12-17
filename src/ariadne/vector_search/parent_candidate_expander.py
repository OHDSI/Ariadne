# Copyright 2025 Observational Health Data Sciences and Informatics
#
# This file is part of Ariadne
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List, Optional

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, MetaData, Table, select

from ariadne.utils.utils import get_environment_variable, get_vocab_connection_string

load_dotenv()


def _query_parents(concept_ids: List[int], domain_ids: Optional[List[str]]) -> pd.DataFrame:
    vocabulary_schema = get_environment_variable("VOCAB_SCHEMA")
    engine = create_engine(get_vocab_connection_string())

    metadata = MetaData()
    concept = Table("concept", metadata, schema=vocabulary_schema, autoload_with=engine)
    concept_ancestor = Table("concept_ancestor", metadata, schema=vocabulary_schema, autoload_with=engine)

    query = (
        select(
            concept_ancestor.c.descendant_concept_id.label("child_concept_id"),
            concept.c.concept_id.label("parent_concept_id"),
            concept.c.concept_name.label("parent_concept_name"),
        )
        .select_from(concept_ancestor)
        .join(concept, concept_ancestor.c.ancestor_concept_id == concept.c.concept_id)
        .where(concept_ancestor.c.descendant_concept_id.in_(concept_ids))
        .where(concept_ancestor.c.min_levels_of_separation == 1)
        .where(concept.c.standard_concept == "S")
    )
    if domain_ids:
        query = query.where(concept.c.domain_id.in_(domain_ids))

    with engine.connect() as connection:
        result = connection.execute(query)
        return pd.DataFrame(result.fetchall(), columns=result.keys())


def merge_parent_candidates(
    candidates: pd.DataFrame,
    parents: pd.DataFrame,
    source_id_column: str = "source_code",
    concept_id_column: str = "matched_concept_id",
    concept_name_column: str = "matched_concept_name",
    match_score_column: str = "match_score",
    match_rank_column: str = "match_rank",
    max_rank: int = 10,
) -> pd.DataFrame:
    """
    Appends the given parent concepts as extra candidates for every source term that has one of their children among
    its top candidates. Parents that are already a candidate for that source term are not added again.

    Args:
        candidates: DataFrame with one row per source term - candidate concept pair.
        parents: DataFrame with columns child_concept_id, parent_concept_id, and parent_concept_name.
        source_id_column: Name of the column with the unique source term IDs.
        concept_id_column: Name of the column with candidate concept IDs.
        concept_name_column: Name of the column with candidate concept names.
        match_score_column: Name of the column with match scores. Left empty for added parents.
        match_rank_column: Name of the column with match ranks. Left empty for added parents.
        max_rank: Only candidates with a rank up to and including this value are expanded.

    Returns:
        The candidates DataFrame with the parent candidates appended.
    """
    seeds = candidates[candidates[match_rank_column] <= max_rank]
    seeds = seeds[[source_id_column, concept_id_column]].merge(
        parents, left_on=concept_id_column, right_on="child_concept_id"
    )
    seeds = seeds.drop_duplicates(subset=[source_id_column, "parent_concept_id"])
    existing = candidates[[source_id_column, concept_id_column]].rename(
        columns={concept_id_column: "parent_concept_id"}
    )
    seeds = seeds.merge(existing, on=[source_id_column, "parent_concept_id"], how="left", indicator=True)
    seeds = seeds[seeds["_merge"] == "left_only"]
    if seeds.empty:
        return candidates

    candidate_columns = [concept_id_column, concept_name_column, match_score_column, match_rank_column]
    source_columns = [column for column in candidates.columns if column not in candidate_columns]
    source_rows = candidates[source_columns].drop_duplicates(subset=[source_id_column])
    new_rows = seeds[[source_id_column, "parent_concept_id", "parent_concept_name"]].merge(
        source_rows, on=source_id_column
    )
    new_rows = new_rows.rename(
        columns={"parent_concept_id": concept_id_column, "parent_concept_name": concept_name_column}
    )
    return pd.concat([candidates, new_rows], ignore_index=True)[candidates.columns]


def add_parent_candidates(
    candidates: pd.DataFrame,
    source_id_column: str = "source_code",
    concept_id_column: str = "matched_concept_id",
    concept_name_column: str = "matched_concept_name",
    match_score_column: str = "match_score",
    match_rank_column: str = "match_rank",
    max_rank: int = 10,
    domain_ids: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Adds the direct standard parents (from concept_ancestor) of the top candidates as extra candidates, so the LLM can
    fall back to the closest higher-level concept when none of the search results is an exact match.

    Args:
        candidates: DataFrame with one row per source term - candidate concept pair, as returned by a concept searcher.
        source_id_column: Name of the column with the unique source term IDs.
        concept_id_column: Name of the column with candidate concept IDs.
        concept_name_column: Name of the column with candidate concept names.
        match_score_column: Name of the column with match scores. Left empty for added parents.
        match_rank_column: Name of the column with match ranks. Left empty for added parents.
        max_rank: Only candidates with a rank up to and including this value are expanded.
        domain_ids: Optional list of domain IDs the parents must belong to.

    Returns:
        The candidates DataFrame with the parent candidates appended.
    """
    if candidates.empty:
        return candidates
    seed_ids = candidates.loc[candidates[match_rank_column] <= max_rank, concept_id_column].unique().tolist()
    if not seed_ids:
        return candidates
    parents = _query_parents(concept_ids=[int(concept_id) for concept_id in seed_ids], domain_ids=domain_ids)
    return merge_parent_candidates(
        candidates=candidates,
        parents=parents,
        source_id_column=source_id_column,
        concept_id_column=concept_id_column,
        concept_name_column=concept_name_column,
        match_score_column=match_score_column,
        match_rank_column=match_rank_column,
        max_rank=max_rank,
    )
