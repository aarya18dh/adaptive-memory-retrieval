import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.retrieval import (
    retrieve_locomo_memories,
    retrieve_locomo_recency_memories,
    retrieve_locomo_adaptive_memories,
    retrieve_locomo_combined_adaptive,
    explain_query_mode,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Adaptive Memory Retrieval",
    page_icon="🧠",
    layout="wide",
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_locomo():
    with open(
        "data/locomo10.json",
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


data = load_locomo()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_best_evidence_rank(results, ground_truth_ids):

    for rank, result in enumerate(
        results,
        start=1,
    ):

        dialogue_id = result[1]

        if dialogue_id in ground_truth_ids:
            return rank

    return None


def get_sample(conversation_id):

    for sample in data:

        if sample["sample_id"] == conversation_id:
            return sample

    return None


def get_session_keys(conversation):

    return sorted(
        [
            key
            for key in conversation.keys()
            if key.startswith("session_")
            and not key.endswith("_date_time")
        ],
        key=lambda x: int(
            x.split("_")[1]
        ),
    )


def get_preview_turns(
    sample,
    limit=6,
):

    conversation = sample[
        "conversation"
    ]

    preview = []

    session_keys = get_session_keys(
        conversation
    )

    for session_key in session_keys:

        turns = conversation.get(
            session_key,
            [],
        )

        for turn in turns:

            preview.append(
                {
                    "session": session_key,
                    "speaker": turn.get(
                        "speaker",
                        "Unknown",
                    ),
                    "text": turn.get(
                        "text",
                        "",
                    ),
                    "dialogue_id": turn.get(
                        "dia_id",
                        "",
                    ),
                }
            )

            if len(preview) >= limit:
                return preview

    return preview


def get_questions(sample):

    return [
        qa
        for qa in sample.get(
            "qa",
            [],
        )
        if qa.get("question")
    ]


# =========================================================
# HEADER
# =========================================================

st.title(
    "Adaptive Memory Retrieval for AI Agents"
)

st.write(
    """
    How different memory retrieval strategies search
    long-term conversational memories.
    """
)

st.divider()


# =========================================================
# TABS
# =========================================================

demo_tab, results_tab = st.tabs(
    [
        "Memory Retrieval Demo",
        "Evaluation Results",
    ]
)


# =========================================================
# TAB 1 — MEMORY RETRIEVAL DEMO
# =========================================================

with demo_tab:

    # -----------------------------------------------------
    # SIDEBAR
    # -----------------------------------------------------

    st.sidebar.header(
        "Retrieval Settings"
    )

    conversation_ids = [
        sample["sample_id"]
        for sample in data
    ]

    conversation_id = st.sidebar.selectbox(
        "Conversation",
        conversation_ids,
    )

    method = st.sidebar.selectbox(
        "Retrieval Method",
        [
            "Semantic",
            "Recency",
            "Adaptive Recency",
            "Combined Adaptive",
        ],
    )

    top_k = st.sidebar.slider(
        "Number of memories",
        min_value=1,
        max_value=10,
        value=5,
    )

    method_descriptions = {

        "Semantic":
            "Ranks memories using embedding similarity only.",

        "Recency":
            "Combines semantic similarity with memory recency.",

        "Adaptive Recency":
            "Uses recency only when the query suggests current information.",

        "Combined Adaptive":
            "Chooses between semantic, temporal, and recency-based retrieval.",
    }

    st.sidebar.info(
        method_descriptions[method]
    )


    # -----------------------------------------------------
    # CONVERSATION
    # -----------------------------------------------------

    sample = get_sample(
        conversation_id
    )

    conversation = sample[
        "conversation"
    ]


    # -----------------------------------------------------
    # CONVERSATION OVERVIEW
    # -----------------------------------------------------

    st.subheader(
        "Conversation Overview"
    )

    speaker_a = conversation.get(
        "speaker_a",
        "Speaker A",
    )

    speaker_b = conversation.get(
        "speaker_b",
        "Speaker B",
    )

    col1, col2, col3 = st.columns(
        3
    )

    with col1:

        st.metric(
            "Conversation",
            conversation_id,
        )

    with col2:

        st.metric(
            "Participant 1",
            speaker_a,
        )

    with col3:

        st.metric(
            "Participant 2",
            speaker_b,
        )


    # -----------------------------------------------------
    # CONVERSATION PREVIEW
    # -----------------------------------------------------

    with st.expander(
        "View sample conversation",
        expanded=True,
    ):

        preview_turns = get_preview_turns(
            sample,
            limit=6,
        )

        for turn in preview_turns:

            st.markdown(
                f"""
                **{turn['speaker']}**
                · `{turn['dialogue_id']}`
                · {turn['session']}

                {turn['text']}
                """
            )

            st.divider()


    # -----------------------------------------------------
    # QUERY SECTION
    # -----------------------------------------------------

    st.subheader(
        "Ask a Memory Question"
    )

    qa_items = get_questions(
        sample
    )

    query_type = st.radio(
        "Query source",
        [
            "Use a LoCoMo sample question",
            "Write my own question",
        ],
        horizontal=True,
    )


    if query_type == "Use a LoCoMo sample question":

        selected_question = st.selectbox(
            "Choose a question",
            [
                qa["question"]
                for qa in qa_items
            ],
        )

        selected_qa = next(
            qa
            for qa in qa_items
            if qa["question"]
            == selected_question
        )

        query = selected_question

        with st.expander(
            "View ground-truth information"
        ):

            st.write(
                f"**Expected Answer:** "
                f"{selected_qa.get('answer', 'Not available')}"
            )

            evidence_ids = selected_qa.get(
                "evidence",
                [],
            )

            st.write(
                f"**Evidence Dialogue IDs:** "
                f"{', '.join(evidence_ids)}"
            )

            st.write(
                f"**LoCoMo Category:** "
                f"{selected_qa.get('category', 'Unknown')}"
            )


    else:

        selected_qa = None

        query = st.text_input(
            "Enter your question",
            placeholder=(
                "Example: When did Caroline attend "
                "the LGBTQ support group?"
            ),
        )


    # -----------------------------------------------------
    # RETRIEVAL BUTTON
    # -----------------------------------------------------

    retrieve_button = st.button(
        "Retrieve Memories",
        type="primary",
    )


    # -----------------------------------------------------
    # RETRIEVAL
    # -----------------------------------------------------

    if retrieve_button:

        if not query.strip():

            st.warning(
                "Please enter or select a question."
            )

        else:

            with st.spinner(
                "Searching the memory database..."
            ):

                if method == "Semantic":

                    results = retrieve_locomo_memories(
                        query,
                        conversation_id,
                        top_k=top_k,
                    )

                elif method == "Recency":

                    results = retrieve_locomo_recency_memories(
                        query,
                        conversation_id,
                        top_k=top_k,
                    )

                elif method == "Adaptive Recency":

                    results = retrieve_locomo_adaptive_memories(
                        query,
                        conversation_id,
                        top_k=top_k,
                    )

                else:

                    results = retrieve_locomo_combined_adaptive(
                        query,
                        conversation_id,
                        top_k=top_k,
                    )


            # -------------------------------------------------
            # GROUND TRUTH
            # -------------------------------------------------

            ground_truth_ids = set()

            if selected_qa is not None:

                ground_truth_ids = set(
                    selected_qa.get(
                        "evidence",
                        [],
                    )
                )


            # -------------------------------------------------
            # BEST EVIDENCE RANK
            # -------------------------------------------------

            best_evidence_rank = (
                get_best_evidence_rank(
                    results,
                    ground_truth_ids,
                )
            )


            # -------------------------------------------------
            # RESULT SUMMARY
            # -------------------------------------------------

            st.divider()

            st.subheader(
                "Result Summary"
            )

            summary_col1, summary_col2, summary_col3 = st.columns(
                3
            )


            with summary_col1:

                if selected_qa is None:

                    st.metric(
                        "Ground-truth Evidence",
                        "Not available",
                    )

                elif best_evidence_rank is not None:

                    st.metric(
                        "Ground-truth Evidence",
                        "Found",
                    )

                else:

                    st.metric(
                        "Ground-truth Evidence",
                        "Not found",
                    )


            with summary_col2:

                if selected_qa is None:

                    st.metric(
                        "Best Evidence Rank",
                        "-",
                    )

                elif best_evidence_rank is not None:

                    st.metric(
                        "Best Evidence Rank",
                        best_evidence_rank,
                    )

                else:

                    st.metric(
                        "Best Evidence Rank",
                        f">{top_k}",
                    )


            with summary_col3:

                if (
                    method == "Combined Adaptive"
                    and results
                ):

                    selected_mode = results[0][-1]

                    _, mode_reason = explain_query_mode(
                        query
                    )

                    st.metric(
                        "Selected Mode",
                        selected_mode.capitalize(),
                    )

                    st.caption(
                        mode_reason
                    )


                elif (
                    method == "Adaptive Recency"
                    and results
                ):

                    use_recency = results[0][-1]

                    st.metric(
                        "Recency Used",
                        (
                            "Yes"
                            if use_recency
                            else "No"
                        ),
                    )

                else:

                    st.metric(
                        "Retrieval Method",
                        method,
                    )


            # -------------------------------------------------
            # LIVE SCORE GRAPH
            # -------------------------------------------------

            st.divider()

            st.subheader(
                "Live Retrieval Score Analysis"
            )

            chart_rows = []

            for rank, result in enumerate(
                results,
                start=1,
            ):

                dialogue_id = result[1]


                if method == "Semantic":

                    distance = result[6]

                    similarity = (
                        1 - distance
                    )

                    chart_rows.append(
                        {
                            "Dialogue": dialogue_id,
                            "Similarity": similarity,
                        }
                    )


                elif method == "Recency":

                    similarity = result[7]
                    recency = result[8]
                    final_score = result[9]

                    chart_rows.append(
                        {
                            "Dialogue": dialogue_id,
                            "Similarity": similarity,
                            "Recency": recency,
                            "Final Score": final_score,
                        }
                    )


                elif method == "Adaptive Recency":

                    similarity = result[7]
                    recency = result[8]
                    final_score = result[9]

                    chart_rows.append(
                        {
                            "Dialogue": dialogue_id,
                            "Similarity": similarity,
                            "Recency": recency,
                            "Final Score": final_score,
                        }
                    )


                else:

                    similarity = result[7]
                    recency = result[8]
                    temporal_score = result[9]
                    final_score = result[10]

                    chart_rows.append(
                        {
                            "Dialogue": dialogue_id,
                            "Similarity": similarity,
                            "Recency": recency,
                            "Temporal Score": temporal_score,
                            "Final Score": final_score,
                        }
                    )


            chart_df = pd.DataFrame(
                chart_rows
            )

            st.bar_chart(
                chart_df.set_index(
                    "Dialogue"
                )
            )


            # =================================================
            # LIVE METHOD COMPARISON
            # =================================================

            if selected_qa is not None:

                st.divider()

                st.subheader(
                    "Live Method Comparison"
                )

                st.write(
                    """
                    This compares where the correct
                    ground-truth evidence appears under
                    each retrieval method for the current
                    question.
                    """
                )

                comparison_ground_truth = set(
                    selected_qa.get(
                        "evidence",
                        [],
                    )
                )


                with st.spinner(
                    "Comparing all retrieval methods..."
                ):

                    semantic_results = retrieve_locomo_memories(
                        query,
                        conversation_id,
                        top_k=10,
                    )

                    recency_results = retrieve_locomo_recency_memories(
                        query,
                        conversation_id,
                        top_k=10,
                    )

                    adaptive_results = retrieve_locomo_adaptive_memories(
                        query,
                        conversation_id,
                        top_k=10,
                    )

                    combined_results = retrieve_locomo_combined_adaptive(
                        query,
                        conversation_id,
                        top_k=10,
                    )


                semantic_rank = get_best_evidence_rank(
                    semantic_results,
                    comparison_ground_truth,
                )

                recency_rank = get_best_evidence_rank(
                    recency_results,
                    comparison_ground_truth,
                )

                adaptive_rank = get_best_evidence_rank(
                    adaptive_results,
                    comparison_ground_truth,
                )

                combined_rank = get_best_evidence_rank(
                    combined_results,
                    comparison_ground_truth,
                )


                # ---------------------------------------------
                # METRIC CARDS
                # ---------------------------------------------

                c1, c2, c3, c4 = st.columns(
                    4
                )


                with c1:

                    st.metric(
                        "Semantic",
                        (
                            f"Rank {semantic_rank}"
                            if semantic_rank is not None
                            else ">10"
                        ),
                    )


                with c2:

                    st.metric(
                        "Recency",
                        (
                            f"Rank {recency_rank}"
                            if recency_rank is not None
                            else ">10"
                        ),
                    )


                with c3:

                    st.metric(
                        "Adaptive Recency",
                        (
                            f"Rank {adaptive_rank}"
                            if adaptive_rank is not None
                            else ">10"
                        ),
                    )


                with c4:

                    st.metric(
                        "Combined Adaptive",
                        (
                            f"Rank {combined_rank}"
                            if combined_rank is not None
                            else ">10"
                        ),
                    )


                # ---------------------------------------------
                # COMPARISON DATA
                # ---------------------------------------------

                comparison_data = pd.DataFrame(
                    {
                        "Method": [
                            "Semantic",
                            "Recency",
                            "Adaptive Recency",
                            "Combined Adaptive",
                        ],

                        "Evidence Rank": [
                            (
                                semantic_rank
                                if semantic_rank is not None
                                else 11
                            ),
                            (
                                recency_rank
                                if recency_rank is not None
                                else 11
                            ),
                            (
                                adaptive_rank
                                if adaptive_rank is not None
                                else 11
                            ),
                            (
                                combined_rank
                                if combined_rank is not None
                                else 11
                            ),
                        ],
                    }
                )


                # ---------------------------------------------
                # COMPARISON GRAPH
                # ---------------------------------------------

                st.bar_chart(
                    comparison_data.set_index(
                        "Method"
                    )
                )

                st.caption(
                    """
                    Lower rank is better. A value of 11
                    means the ground-truth evidence was
                    not retrieved within the Top 10.
                    """
                )


            # -------------------------------------------------
            # RETRIEVED MEMORIES
            # -------------------------------------------------

            st.divider()

            st.subheader(
                "Retrieved Memories"
            )


            for rank, result in enumerate(
                results,
                start=1,
            ):


                # =============================================
                # SEMANTIC
                # =============================================

                if method == "Semantic":

                    (
                        memory_id,
                        dialogue_id,
                        content,
                        speaker,
                        session_id,
                        created_at,
                        distance,
                    ) = result

                    similarity = (
                        1 - distance
                    )

                    is_ground_truth = (
                        dialogue_id
                        in ground_truth_ids
                    )

                    with st.container(
                        border=True
                    ):

                        st.markdown(
                            f"### Rank {rank}"
                        )

                        if is_ground_truth:

                            st.success(
                                "✓ Ground-truth evidence"
                            )

                        st.write(
                            content
                        )

                        c1, c2, c3 = st.columns(
                            3
                        )

                        c1.write(
                            f"**Speaker:** {speaker}"
                        )

                        c2.write(
                            f"**Session:** {session_id}"
                        )

                        c3.write(
                            f"**Dialogue:** {dialogue_id}"
                        )

                        st.caption(
                            f"Timestamp: {created_at}"
                        )

                        st.metric(
                            "Semantic Similarity",
                            f"{similarity:.3f}",
                        )


                # =============================================
                # RECENCY
                # =============================================

                elif method == "Recency":

                    (
                        memory_id,
                        dialogue_id,
                        content,
                        speaker,
                        session_id,
                        created_at,
                        distance,
                        similarity,
                        recency,
                        final_score,
                    ) = result

                    is_ground_truth = (
                        dialogue_id
                        in ground_truth_ids
                    )

                    with st.container(
                        border=True
                    ):

                        st.markdown(
                            f"### Rank {rank}"
                        )

                        if is_ground_truth:

                            st.success(
                                "✓ Ground-truth evidence"
                            )

                        st.write(
                            content
                        )

                        c1, c2, c3 = st.columns(
                            3
                        )

                        c1.write(
                            f"**Speaker:** {speaker}"
                        )

                        c2.write(
                            f"**Session:** {session_id}"
                        )

                        c3.write(
                            f"**Dialogue:** {dialogue_id}"
                        )

                        st.caption(
                            f"Timestamp: {created_at}"
                        )

                        s1, s2, s3 = st.columns(
                            3
                        )

                        s1.metric(
                            "Similarity",
                            f"{similarity:.3f}",
                        )

                        s2.metric(
                            "Recency",
                            f"{recency:.3f}",
                        )

                        s3.metric(
                            "Final Score",
                            f"{final_score:.3f}",
                        )


                # =============================================
                # ADAPTIVE RECENCY
                # =============================================

                elif method == "Adaptive Recency":

                    (
                        memory_id,
                        dialogue_id,
                        content,
                        speaker,
                        session_id,
                        created_at,
                        distance,
                        similarity,
                        recency,
                        final_score,
                        use_recency,
                    ) = result

                    is_ground_truth = (
                        dialogue_id
                        in ground_truth_ids
                    )

                    with st.container(
                        border=True
                    ):

                        st.markdown(
                            f"### Rank {rank}"
                        )

                        if is_ground_truth:

                            st.success(
                                "✓ Ground-truth evidence"
                            )

                        st.write(
                            content
                        )

                        c1, c2, c3 = st.columns(
                            3
                        )

                        c1.write(
                            f"**Speaker:** {speaker}"
                        )

                        c2.write(
                            f"**Session:** {session_id}"
                        )

                        c3.write(
                            f"**Dialogue:** {dialogue_id}"
                        )

                        st.caption(
                            f"Timestamp: {created_at}"
                        )

                        s1, s2, s3 = st.columns(
                            3
                        )

                        s1.metric(
                            "Similarity",
                            f"{similarity:.3f}",
                        )

                        s2.metric(
                            "Recency",
                            f"{recency:.3f}",
                        )

                        s3.metric(
                            "Final Score",
                            f"{final_score:.3f}",
                        )

                        if use_recency:

                            st.info(
                                "Recency weighting was activated."
                            )

                        else:

                            st.caption(
                                "Semantic retrieval used "
                                "without recency weighting."
                            )


                # =============================================
                # COMBINED ADAPTIVE
                # =============================================

                else:

                    (
                        memory_id,
                        dialogue_id,
                        content,
                        speaker,
                        session_id,
                        created_at,
                        distance,
                        similarity,
                        recency,
                        temporal_score,
                        final_score,
                        mode,
                    ) = result

                    is_ground_truth = (
                        dialogue_id
                        in ground_truth_ids
                    )

                    with st.container(
                        border=True
                    ):

                        rank_col, mode_col = st.columns(
                            [3, 1]
                        )

                        with rank_col:

                            st.markdown(
                                f"### Rank {rank}"
                            )

                        with mode_col:

                            st.markdown(
                                f"**Mode:** `{mode}`"
                            )

                        if is_ground_truth:

                            st.success(
                                "✓ Ground-truth evidence"
                            )

                        st.write(
                            content
                        )

                        c1, c2, c3 = st.columns(
                            3
                        )

                        c1.write(
                            f"**Speaker:** {speaker}"
                        )

                        c2.write(
                            f"**Session:** {session_id}"
                        )

                        c3.write(
                            f"**Dialogue:** {dialogue_id}"
                        )

                        st.caption(
                            f"Timestamp: {created_at}"
                        )

                        s1, s2, s3, s4 = st.columns(
                            4
                        )

                        s1.metric(
                            "Similarity",
                            f"{similarity:.3f}",
                        )

                        s2.metric(
                            "Recency",
                            f"{recency:.3f}",
                        )

                        s3.metric(
                            "Temporal",
                            f"{temporal_score:.3f}",
                        )

                        s4.metric(
                            "Final Score",
                            f"{final_score:.3f}",
                        )


# =========================================================
# TAB 2 — EVALUATION RESULTS
# =========================================================

with results_tab:

    st.header(
        "Evaluation Results"
    )

    st.write(
        """
        The retrieval methods were evaluated on 1,982
        annotated questions from the LoCoMo dataset.
        """
    )


    try:

        results_df = pd.read_csv(
            "evaluation/locomo_results.csv"
        )

        overall = results_df[
            results_df["scope"] == "all"
        ].copy()


        # -------------------------------------------------
        # KEY METRICS
        # -------------------------------------------------

        semantic_row = overall[
            overall["method"]
            == "semantic"
        ].iloc[0]

        combined_row = overall[
            overall["method"]
            == "combined_adaptive"
        ].iloc[0]


        m1, m2, m3 = st.columns(
            3
        )

        m1.metric(
            "Semantic Hit@10",
            f"{semantic_row['hit_at_10']:.3f}",
        )

        m2.metric(
            "Combined Adaptive Hit@10",
            f"{combined_row['hit_at_10']:.3f}",
        )

        improvement = (
            combined_row["hit_at_10"]
            - semantic_row["hit_at_10"]
        )

        m3.metric(
            "Hit@10 Improvement",
            f"+{improvement:.3f}",
        )


        st.divider()


        # -------------------------------------------------
        # HIT@K
        # -------------------------------------------------

        st.subheader(
            "Hit@K Comparison"
        )

        hit_columns = [
            "hit_at_1",
            "hit_at_3",
            "hit_at_5",
            "hit_at_10",
        ]

        hit_df = overall.set_index(
            "method"
        )[hit_columns].T

        hit_df.index = [
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "Hit@10",
        ]


        fig1, ax1 = plt.subplots(
            figsize=(9, 5)
        )

        hit_df.plot(
            kind="bar",
            ax=ax1,
        )

        ax1.set_title(
            "LoCoMo Retrieval Performance"
        )

        ax1.set_xlabel(
            "Retrieval Cutoff"
        )

        ax1.set_ylabel(
            "Hit Rate"
        )

        ax1.set_ylim(
            0,
            0.4,
        )

        ax1.tick_params(
            axis="x",
            rotation=0,
        )

        ax1.legend(
            title="Method"
        )

        fig1.tight_layout()

        st.pyplot(
            fig1
        )

        plt.close(
            fig1
        )


        # -------------------------------------------------
        # RECALL
        # -------------------------------------------------

        st.subheader(
            "Evidence Recall"
        )

        recall_columns = [
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
        ]

        recall_df = overall.set_index(
            "method"
        )[recall_columns].T

        recall_df.index = [
            "Recall@1",
            "Recall@3",
            "Recall@5",
            "Recall@10",
        ]


        fig2, ax2 = plt.subplots(
            figsize=(9, 5)
        )

        recall_df.plot(
            kind="bar",
            ax=ax2,
        )

        ax2.set_title(
            "LoCoMo Evidence Recall"
        )

        ax2.set_xlabel(
            "Retrieval Cutoff"
        )

        ax2.set_ylabel(
            "Evidence Recall"
        )

        ax2.set_ylim(
            0,
            0.35,
        )

        ax2.tick_params(
            axis="x",
            rotation=0,
        )

        ax2.legend(
            title="Method"
        )

        fig2.tight_layout()

        st.pyplot(
            fig2
        )

        plt.close(
            fig2
        )


        # -------------------------------------------------
        # TEMPORAL QUESTIONS
        # -------------------------------------------------

        st.subheader(
            "Temporal Question Performance"
        )

        temporal_data = pd.DataFrame(
            {
                "Method": [
                    "Semantic",
                    "Temporal-aware",
                ],

                "Hit@10": [
                    0.330,
                    0.368,
                ],
            }
        )


        fig3, ax3 = plt.subplots(
            figsize=(7, 4)
        )

        ax3.bar(
            temporal_data["Method"],
            temporal_data["Hit@10"],
        )

        ax3.set_title(
            "Hit@10 on Temporal Questions"
        )

        ax3.set_ylabel(
            "Hit@10"
        )

        ax3.set_ylim(
            0,
            0.4,
        )

        fig3.tight_layout()

        st.pyplot(
            fig3
        )

        plt.close(
            fig3
        )


        # -------------------------------------------------
        # LATENCY
        # -------------------------------------------------

        st.subheader(
            "Latency Benchmark"
        )

        try:

            latency_df = pd.read_csv(
                "evaluation/latency_benchmark_results.csv"
            )

            display_names = {

                "semantic":
                    "Semantic",

                "recency":
                    "Recency",

                "adaptive_recency":
                    "Adaptive Recency",

                "combined_adaptive":
                    "Combined Adaptive",
            }

            latency_df[
                "display_name"
            ] = latency_df[
                "method"
            ].map(
                display_names
            )


            fig4, ax4 = plt.subplots(
                figsize=(9, 5)
            )

            ax4.bar(
                latency_df["display_name"],
                latency_df["mean_ms"],
                yerr=latency_df["std_ms"],
                capsize=5,
            )

            ax4.set_title(
                "Repeated Query Latency Benchmark"
            )

            ax4.set_xlabel(
                "Retrieval Method"
            )

            ax4.set_ylabel(
                "Mean Latency (ms)"
            )

            ax4.tick_params(
                axis="x",
                rotation=15,
            )

            fig4.tight_layout()

            st.pyplot(
                fig4
            )

            plt.close(
                fig4
            )


        except FileNotFoundError:

            st.warning(
                "Latency benchmark results file was not found."
            )


        # -------------------------------------------------
        # FINDINGS
        # -------------------------------------------------

        st.subheader(
            "Main Findings"
        )

        st.markdown(
            """
            - Semantic similarity provides a useful baseline,
              but it does not always retrieve the correct
              evidence.

            - Applying recency to every query reduced retrieval
              performance.

            - The combined adaptive method achieved the best
              overall retrieval performance.

            - The largest improvement occurred for temporal
              questions, where Hit@10 increased from **0.330**
              to **0.368**.

            - The combined adaptive method has slightly higher
              latency because of the additional reranking logic.
            """
        )


    except FileNotFoundError:

        st.error(
            "Could not find evaluation/locomo_results.csv."
        )