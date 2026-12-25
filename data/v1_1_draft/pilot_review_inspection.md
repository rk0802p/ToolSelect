# Automated Inspection of 100-Item Pilot Review Sample (Phase 5.1F)

> **Automated audit only — ZERO human verdicts completed.** All `owner_verdict` values in `data/pilot/review_sample_seed42.json` remain `pending`.

- **Total items:** 100
- **Train/Dev items:** 85
- **Isolated `pilot_test` items:** 15
- **Proposed dispositions:** `{'exclude_exact_catalog_overlap': 19, 'queue_for_human_review': 81}`

## Train / Dev Items (Development Inspection)

| ID | Split | Priority | Label | Proposed Disposition | Automated Note |
| --- | --- | --- | --- | --- | --- |
| `ex_000006` | `train` | `random_single_tool` | `commerce.cancel_order` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000012` | `train` | `adversarial` | `commerce.cancel_order` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000017` | `train` | `contrastive_pair` | `commerce.cancel_order` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000078` | `train` | `missing_args` | `commerce.request_refund` | `queue_for_human_review` |  |
| `ex_000117` | `train` | `challenge` | `communication.draft_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000119` | `train` | `missing_args` | `communication.draft_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000130` | `dev` | `hard_negative` | `communication.schedule_notification` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000132` | `train` | `random_single_tool` | `communication.schedule_notification` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000161` | `dev` | `contrastive_pair` | `communication.send_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000166` | `train` | `adversarial` | `communication.send_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000177` | `train` | `missing_args` | `communication.send_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000180` | `train` | `missing_args` | `communication.send_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000181` | `dev` | `exact_catalog_example_overlap` | `communication.send_internal_message` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000187` | `train` | `hard_negative` | `communication.send_internal_message` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000201` | `train` | `exact_catalog_example_overlap` | `documents.archive_document` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000211` | `train` | `random_single_tool` | `documents.archive_document` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000214` | `train` | `adversarial` | `documents.archive_document` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000261` | `train` | `exact_catalog_example_overlap` | `documents.search_documents` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000263` | `train` | `exact_catalog_example_overlap` | `documents.search_documents` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000278` | `dev` | `missing_args` | `documents.search_documents` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000280` | `train` | `missing_args` | `documents.search_documents` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000281` | `train` | `exact_catalog_example_overlap` | `documents.summarize_document` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000297` | `train` | `missing_args` | `documents.summarize_document` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000301` | `train` | `contrastive_pair` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000302` | `train` | `hard_negative` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000309` | `train` | `hard_negative` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000310` | `dev` | `adversarial` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000319` | `train` | `missing_args` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000353` | `train` | `random_single_tool` | `finance.get_invoice_details` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000361` | `train` | `contrastive_pair` | `finance.get_payment_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000364` | `train` | `exact_catalog_example_overlap` | `finance.get_payment_status` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000376` | `train` | `hard_negative` | `finance.get_payment_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000381` | `train` | `contrastive_pair` | `finance.search_invoices` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000382` | `train` | `exact_catalog_example_overlap` | `finance.search_invoices` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000384` | `train` | `exact_catalog_example_overlap` | `finance.search_invoices` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000421` | `dev` | `exact_catalog_example_overlap` | `projects.create_task` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000441` | `train` | `exact_catalog_example_overlap` | `projects.get_sprint_summary` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000445` | `train` | `hard_negative` | `projects.get_sprint_summary` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000461` | `train` | `exact_catalog_example_overlap` | `projects.search_tasks` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000478` | `train` | `hard_negative` | `projects.search_tasks` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000481` | `train` | `contrastive_pair` | `projects.update_task_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000485` | `train` | `hard_negative` | `projects.update_task_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000498` | `train` | `missing_args` | `projects.update_task_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000501` | `train` | `exact_catalog_example_overlap` | `support.add_ticket_note` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000537` | `train` | `exact_catalog_example_overlap` | `support.create_ticket` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000547` | `train` | `adversarial` | `support.escalate_ticket` | `queue_for_human_review` |  |
| `ex_000557` | `train` | `challenge` | `support.escalate_ticket` | `queue_for_human_review` |  |
| `ex_000561` | `train` | `exact_catalog_example_overlap` | `support.search_tickets` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000581` | `train` | `exact_catalog_example_overlap` | `support.update_ticket_status` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000583` | `train` | `exact_catalog_example_overlap` | `support.update_ticket_status` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000584` | `train` | `exact_catalog_example_overlap` | `support.update_ticket_status` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000597` | `train` | `missing_args` | `support.update_ticket_status` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000601` | `dev` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000602` | `dev` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000604` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000610` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000614` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000616` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000629` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000642` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000643` | `dev` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000651` | `train` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000703` | `dev` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000717` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000718` | `train` | `hard_negative` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000721` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000732` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000738` | `dev` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000739` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000744` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000755` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000762` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000763` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000767` | `train` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000784` | `dev` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000808` | `train` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000812` | `train` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000814` | `train` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000836` | `train` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000842` | `train` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000850` | `train` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000855` | `dev` | `hard_negative` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000858` | `train` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000887` | `train` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000900` | `train` | `hard_negative` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |

## Isolated `pilot_test` Items (Sealed — Excluded From Dev Decisions)

| ID | Split | Priority | Label | Proposed Disposition | Automated Note |
| --- | --- | --- | --- | --- | --- |
| `ex_000036` | `pilot_test` | `adversarial` | `commerce.check_inventory` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000069` | `pilot_test` | `adversarial` | `commerce.request_refund` | `queue_for_human_review` |  |
| `ex_000077` | `pilot_test` | `challenge` | `commerce.request_refund` | `queue_for_human_review` |  |
| `ex_000101` | `pilot_test` | `contrastive_pair` | `communication.draft_email` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000283` | `pilot_test` | `exact_catalog_example_overlap` | `documents.summarize_document` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000317` | `pilot_test` | `contrastive_pair` | `finance.create_invoice` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000401` | `pilot_test` | `exact_catalog_example_overlap` | `projects.assign_task` | `exclude_exact_catalog_overlap` | Matches catalog usage example verbatim (excluded from v1.x datasets). |
| `ex_000611` | `pilot_test` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000620` | `pilot_test` | `near_ood` | `unsupported` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000701` | `pilot_test` | `challenge` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000715` | `pilot_test` | `ambiguous` | `ambiguous` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000797` | `pilot_test` | `multi_intent` | `multi_intent` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000847` | `pilot_test` | `hard_negative` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000853` | `pilot_test` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
| `ex_000873` | `pilot_test` | `no_tool` | `no_tool` | `queue_for_human_review` | No automated contract defect found; awaits genuine human verdict. |
