import publicExamples from '../../backend/public_examples.json';

export { publicExamples };

const protectedTasks = new Set(
  Object.values(publicExamples).flatMap(({ taskId, artifactTasks }) => [taskId, ...artifactTasks]),
);

export function isPublicExampleTask(taskId: string | undefined): boolean {
  return taskId !== undefined && protectedTasks.has(taskId);
}

export function featuredRecordId(taskId?: string) {
  const example = Object.values(publicExamples).find(item => item.taskId === taskId);
  return example && 'featuredRecordId' in example ? example.featuredRecordId : undefined;
}

export function publicExampleHref(example: keyof typeof publicExamples): string {
  const { pdfId, taskId, taskParam } = publicExamples[example];
  const query = new URLSearchParams({ pdf: pdfId, step: '4', [taskParam]: taskId });
  return `/workbench?${query}`;
}
