History & Query API
====================

FFAI maintains four parallel history stores:

+---------------------+-----------------------------------------+----------------------------------------------+
| Store               | Access                                  | Description                                  |
+=====================+=========================================+==============================================+
| ``history``         | ``ffai.history``                        | Raw interaction list                          |
+---------------------+-----------------------------------------+----------------------------------------------+
| ``clean_history``   | ``ffai.clean_history``                  | Cleaned interaction list                      |
+---------------------+-----------------------------------------+----------------------------------------------+
| ``ordered_history`` | ``ffai.ordered_history``                | OrderedPromptHistory with sequence numbers    |
+---------------------+-----------------------------------------+----------------------------------------------+
| ``permanent_history`` | ``ffai.permanent_history``            | PermanentHistory with timestamps, incremental |
+---------------------+-----------------------------------------+----------------------------------------------+

Query methods
-------------

.. code-block:: python

   ffai.history.get_all_interactions()
   ffai.history.get_latest_interaction()
   ffai.history.get_latest_interaction_by_prompt_name("analysis")
   ffai.history.get_last_n_interactions(5)
   ffai.history.get_interaction(sequence_number=3)
   ffai.history.get_model_interactions("mistral-small-latest")
   ffai.history.get_interactions_by_prompt_name("summary")
   ffai.history.get_prompt_history()
   ffai.history.get_response_history()
   ffai.history.get_model_usage_stats()
   ffai.history.get_prompt_name_usage_stats()
   ffai.history.get_prompt_dict()
   ffai.history.get_latest_responses_by_prompt_names(["a", "b"])
   ffai.history.get_formatted_responses(["analysis", "summary"])

DataFrame export
-----------------

.. code-block:: python

   df = ffai.history.history_to_dataframe()
   df = ffai.history.clean_history_to_dataframe()
   df = ffai.history.ordered_history_to_dataframe()
   df = ffai.history.search_history(text="error", model="gpt-4o")
   df = ffai.history.get_model_stats_df()
   df = ffai.history.get_prompt_name_stats_df()
   df = ffai.history.get_response_length_stats()
   df = ffai.history.interaction_counts_by_date()

Persistence
-----------

.. code-block:: python

   ffai.history.persist_all_histories()  # write Parquet to configured directory

Client conversation history
---------------------------

.. code-block:: python

   ffai.get_client_conversation_history()
   ffai.set_client_conversation_history(history)
   ffai.add_client_message("user", "Hello")
   ffai.clear_conversation()
